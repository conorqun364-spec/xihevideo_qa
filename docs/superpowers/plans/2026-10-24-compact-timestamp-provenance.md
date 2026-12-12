# Compact Timestamp Provenance Implementation Plan

> Use test-driven implementation and independent review. Work in the existing
> dirty checkout and preserve all prior edits; no unrelated commits.

**Goal:** Stop quadratic timestamp JSON duplication, preserve vector storage and
all evidence/history, compact existing metadata safely, and rerun the real videos.

**Architecture:** Keep the existing timestamp table and immutable row identities.
Version 2 provenance stores common mapping metadata/timestamps once in one anchor
row per mapping; other rows hold a scoped digest reference plus their own row
metadata. Readers support v1 and v2 and reject missing/mixed/invalid references.
No schema migration or historical migration checksum rewrite is needed. A separate
offline copy-and-validate compactor rewrites only representation, then VACUUMs a
candidate database. Original metadata and vectors remain backed up.

**Tech Stack:** Python, SQLite, existing mapping contracts and pytest.

## Constraints

- Keep source PTS exact, 3 FPS and CurveStream, model-driven answers, and vectors
  in sqlite-vec. Do not remove provenance, source files, history or audit records.
- Build/hash shared metadata once outside the transaction, not once per row.
- Preserve complete group atomicity and validation; no partial mapping publication.
- A compact reference binds the full tenant/org/video/revision/checksum/timeline/
  mapping-version identity. Legacy reads remain supported.
- Old data conversion must verify full semantic equivalence, table counts, integrity
  and foreign keys before switching. Never rewrite a live source database.
- Treat unrelated publication failure (integer duration vs rational end) as a
  bounded prerequisite to real-video verification, not permission to bypass gates.
- Scheduler reservations may only be released after physical termination proof.

## Tasks

- [x] Parent: add provenance codec and linear-size tests, integrate write/read paths
  in storage/media_repository.py. Cover round trip, v1, malformed/missing/mixed
  references, idempotency, scope and unchanged timestamps.
- [x] Independent worker: fix sub-millisecond duration coverage using the existing
  duration quantization contract in services/revision_service.py with regressions;
  never accept a genuinely missing source interval.
- [x] Parent: offline compactor with fail-closed source/candidate validation,
  streamed bounded conversion, restartable staging and verified backup/swap.
- [x] Review new storage representation and maintenance code. Run focused storage,
  media, ingestion and index regressions plus full suite.
- [x] Verify original failed work has drained; preserve recovery receipts and
  histories while restoring startup, then activate the compacted database.
- [x] Restart service and rerun the two WXWork inputs; record sizes, request counts,
  per-stage times and honest limitations. Explain vectors versus JSON to user.

## Alternatives

Compressing every duplicated JSON blob still repeats parsing and timestamp lists;
it treats size but not quadratic work. A new shared-header table is valid but adds
cross-backend migration/foreign-key rollout. An anchored versioned representation
uses the existing grouped read/write boundary with a smaller compatibility surface.

## Verification Notes

- Core codec/repository review findings (ordered row binding and retry validation
  under the writer lock) were fixed and independently re-reviewed.
- Initial full run: 2460 passed, 35 skipped, 2 failures. One compactor fixture was
  edited after test collection and passed in a fresh run. The other exposed the
  inherited Windows shared-file-position polling race in FFmpeg output capture;
  fix only the size checks with fstat and retain strict source PTS validation.
- Fresh codec/compactor/quantization run: 73 passed before the additional
  whole-group malformed-header compactor review fix. Candidate activation must
  wait for the strengthened validator, application reads, and final checks.
- Patched candidate validator: all 7 groups / 8249 rows passed, unchanged bytes.
  Activated 21680128-byte metadata, retained original and backups, released the
  maintenance lock, and restarted successfully. All 33 original vectors preserved.
- Final full regression after semantic/fstat fixes: 2518 passed, 35 skipped.
  Short live input reached ready in 36.836 seconds. Long live input preprocessing
  improved to 8.672 seconds but exposed a separate container-audio tail vs primary
  video duration mismatch. Resolve exact video timeline duration without relaxing
  missing-frame coverage or media resource limits, then rerun long input.
- Duration correction passed 26 new / 304 focused tests. New long upload reached
  ready in 55.810 seconds (preprocessing 8.453 seconds), with 21 evidence items.
  Final local store has 96 vectors; all 33 originals preserved, all 5 ready video
  partitions pass scoped search. Server PID46004 on8765; no active jobs/open leases.
- Final compatibility review identified a zero-duration auxiliary subtitle case.
  Fixed with seven regressions (three red before fix);115 final focused tests
  pass. Latest restart PID51196 on8765, startup complete and zero active jobs.
