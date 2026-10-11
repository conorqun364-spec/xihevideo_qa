# Independent Application Ingestion Review

Date: 2026-10-11. Reviewed against Task 3 and the global constraints in
`docs/superpowers/plans/2026-10-11-complete-application.md`.

Subsequent coordinator verification and internal-cancellation fix are recorded
in [application-verification.md](application-verification.md). Docker, live
ingestion and the full root regression have since been exercised successfully;
the original environment limitations below remain as historical evidence.

Scope: `src/xihevideo_causal_qa/app/ingestion.py` and
`src/xihevideo_causal_qa/app/preprocessing_adapter.py`, with read-only inspection
of the existing scheduler and publication authorities. Ingestion/preprocessing
code was not edited. Findings below describe the reviewed shared-worktree state;
fixes belong to the ingestion owner and require separate verification.

## Verdict

Specification compliance: **PASS for the reviewed ingestion paths after owner
fixes**. Code quality: **PASS for I1 and I2 after targeted regression evidence**.
The original review identified two defects; their reproductions remain below and
the owner verification closing them is recorded after the checks.

## Findings

### I1 [P1] Reconciliation could certify index-only publication (fixed)

Location: `app/ingestion.py:192-211`, especially
`_PublicationBridge.resolve_publication()`.

The original bridge published the index, then activated the media revision.
Cancellation, process failure, or a media CAS failure between those operations
could leave an active index with a staged media revision. Recovery returned the
index receipt without checking the media publication.

Reproduction used actual ingestion, repositories, index publication and scheduler
reconciliation, replacing only provider/remote SDK boundaries. Injecting an
exception immediately before `RevisionService.publish_if_ready()` produced:

```text
analysis: ingestion_publication_failed
media status: staged
active media revision: none
active index: present
scheduler publication before reconciliation: manual_reconcile
resolved receipt: published=true
scheduler publication after reconciliation: published
media status after reconciliation: staged
```

The owner now confirms the active media revision and matching active index under
the publication guard before accepting a receipt; unresolved activation returns
manual reconciliation instead of a published result. Owner tests cover recovery
before and after media activation, including stale, paused, and cancelled fences.

### I2 [P2] Exhausted optional-ASR retries prevented visual publication (fixed)

Location: `app/ingestion.py:491-498`, together with required-stage scheduling in
`_run()`.

The policy declares `asr_required=False`, and permanent unsupported-service
errors become an explicit `asr_unavailable` gap. The original implementation
re-raised retryable provider failures after the final attempt, so transcription
became terminal and dependent indexing could not run even with valid visual
evidence.

Reproduction injected a retryable provider timeout on every transcription call:

```text
ASR attempts: 3
preprocessing: succeeded
captions: succeeded
transcription: failed_terminal
indexing: failed_terminal
persisted visual evidence records: 3
analysis: ingestion_transcription_failed
```

The owner now passes the scheduler attempt into transcription, retains bounded
retries, then records an audited optional-ASR gap on the final optional attempt
and allows visual publication. Cancellation, invalid source identity, and
required-ASR behavior remain failures. Owner tests cover success after retry and
exhaustion to `asr_unavailable` with visual readiness.

## Successful Checks

| Area | Evidence and limit |
| --- | --- |
| Source PTS | A real one-second MP4 with video PTS offset by two seconds completed ingestion. App/core durations were 1000 ms; stored source origin was 2000 ms; sampled evidence was normalized to [0,100) ms. Original positive PTS was retained. This is one exercised offset-media case, not all container/timebase combinations. |
| Sampling | Extraction uses source-preserving `select`, `-copyts`, decoder `showinfo` PTS, and actual packet durations. Unsampled intervals are explicit scan gaps; metadata states bounded partial coverage and coarse boundaries. |
| Evidence lineage | Captions are bound to exact sampled timestamps; immutable evidence references its image/audit artifacts, source revision and checksum. Ingestion action observations remain unresolved pending independent query verification. |
| Publication gate | Required stages precede index publication. Cancellation and rollout fencing are checked inside the index CAS validation. Recovery now confirms both media and index pointers before returning a published receipt. |
| Optional ASR | Unsupported-service failures and exhausted optional retries produce an audit artifact, modality status, and `asr_unavailable`; visual evidence remains publishable. Source-gap forwarding into all answer kinds is present in the query composition. |

## Existing Query Trace Check

Read existing SQLite records in read-only mode. No new query, inference call,
server restart, Docker operation, or broad test suite was started for this check.
The database contained four application queries: three succeeded and one failed.
The most recent query finished at 05:35:53 UTC (13:35:53 local time).

- The failed earlier general query ended with
  `causal_capability_unavailable`. Its ledger contains pending, running, and
  failed-terminal events; it has no tool calls, transcript entries, or answer
  records. This matches the already identified pre-general-workflow server.
- The later temporal query has a verified localization, a passed sufficiency
  audit, and `answered_with_limitations` with `coarse_boundary`.
- The later general query localized and scheduled all three sample frames. Its
  red-frame verification returned partial coverage with
  `causal_evidence_incomplete`; the final answer retained only confirmed content
  and disclosed `verification_status:partial`, `bounded_video_summary`, and
  `coarse_boundary`. The existing observation attributes the rejection to missing
  motion evidence between differently colored/positioned static frames. This is
  the acknowledged visible-state prompt issue, not lost localization ranking.
- All 31 stored query-record digests matched their JSON payloads. The six
  localization/verification artifact files for the two latest runs matched their
  recorded sizes and SHA-256 digests. Frozen questions matched the stored original
  questions. These checks do not certify all transitive source dependencies.
- The old general result still has two UI citation entries for one evidence/time
  pair. The projection fix is on disk; historical rows were not rewritten.
- These traces predate the latest source-gap forwarding and visible-state fixes.
  They cannot validate those changes or disprove Jason's independent replay,
  source-lifecycle, coverage, and cancellation findings. See
  `application-query-review.md` for that separate review.

## Owner Verification

The ingestion owner independently ran:

```text
.venv/Scripts/python.exe -m pytest tests/app/test_ingestion.py -q --tb=short
21 passed in 43.01s

.venv/Scripts/python.exe -m pytest tests/app/test_ingestion.py -k "optional_asr_retries or publication_recovery" -q --tb=short
7 passed, 14 deselected in 25.94s
```

The query owner independently ran 11 targeted query-closure tests in 19.69s;
the current worktree query suite subsequently ran 36 passed in 29.27s on C:.
These are separate from Docker migration verification, which remained stalled.

## Verification Limits

The two ingestion findings were reproduced before the owner fixes using
disposable databases and the real core, with fake provider/SDK boundaries only in
test code. The offset-PTS reproduction completed successfully. The owner tests
above verify the fixes; no full project regression or Docker success is claimed.

C: reported zero free bytes during the original review and a scratch SQLite
migration failed with `database or disk is full`; later targeted runs used a
verified C: temporary directory after space was reclaimed. The remaining ASR
reproduction used scratch storage on E:. Docker verification is blocked
separately and was not treated as a code test result. No unrelated files were
deleted.

An adjacent review note remains outside this report's ownership: in
`app/indexing.py`, `MilvusStore` is constructed before `VectorIndexRuntime`; if
that constructor raises, the store client may not be closed. This is a separate
indexing cleanup item and was not changed here.

This report contains no credentials, provider endpoints, full application/media
identifiers, raw model responses, or private filesystem paths. Source locations
are relative to `src/xihevideo_causal_qa/`; line numbers identify the reviewed
snapshot and may shift as the owners apply fixes.
