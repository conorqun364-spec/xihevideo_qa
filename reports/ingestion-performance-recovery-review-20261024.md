# Ingestion Recovery Review - 2026-10-24

Status: final targeted rereview complete. No remaining actionable safety finding identified within the supported same-host local SQLite, exclusive startup recovery boundary. The five original findings are fixed. R1 is closed by conservative later-host-boot proof; R2 is closed as an explicitly accepted and documented startup-only limitation.

Scope: src/xihevideo_causal_qa/app/ingestion_recovery.py, its startup hook in app/jobs.py, tests/app/test_ingestion_recovery.py, and the recovery boundary in README.md:79-90. Other dirty-worktree changes, including telemetry, are outside this review. Only this report was edited by the reviewer. No production state was accessed.

## Final Findings And Scope

### R1 - Closed: fixed-name media detection replaced by later-boot proof

At app/ingestion_recovery.py:15-36 the probe reads Windows LastBootUpTime or Linux /proc/stat btime and accepts only 0 < last_activity < boot <= current UTC time. Equal boot/activity timestamps, same-boot activity, future boot values, unknown or malformed boot output, missing Linux boot data, command errors, and timeouts do not authorize release.

At lines 91-99 recovery calculates last_activity from every selected work's created_at and non-null expires_at, and from all resource-lease expires_at values for those work IDs, including historical lease rows. It checks this before scheduler mutations. The previous executable-name dependency is removed: custom-named media and changed current configuration do not bypass the boot boundary. Exact ownership and full-batch membership checks remain, and PostgreSQL recovery-required calls still fail closed before mutation at lines 87-88.

The original live renamed-FFmpeg reproduction was valid against the prior implementation. It is retained as historical evidence, not as an outstanding defect against this revision. No process-name heuristic or retrospective executable identity is now needed for this narrow legacy-recovery path.

Scope of this conclusion: the database/work timestamps belong to this same host and are meaningful in the same clock domain. The implementation does not establish provenance for a database copied from another host, restore a prior host's execution inventory, or authorize PostgreSQL failover recovery. Same-boot legacy media remains blocked even if an operator believes it already stopped. Unsupported boot probes fail closed. These limitations must not be bypassed by treating lease expiry, absence of familiar process names, or today's configured binary path as termination evidence.

### R2 - Closed by accepted scope: recovery only at startup

The hook remains at app/jobs.py:177-179, after exclusive ownership and before worker startup. A running manager does not recover quarantined claims merely because submit_analysis is called again. The earlier bounded reproduction of blocked same-process retry remains accurate, but the user has explicitly accepted startup-only support. README.md:85-90 now documents restart after uncertain in-process failure and the additional boot-proof requirement for legacy media. This is no longer a requested change or acceptance blocker.

Do not generalize this startup function into resubmission without separate proof that the relevant callback, scheduler, and children have drained; the same manager can have other live ingestion callbacks.

## Original Findings Closed

| Finding | Current disposition |
| --- | --- |
| Foreign mixed-batch members cancelled | Complete batch and cross-batch membership validation, repeated inside the write transaction. Independent valid mixed-scope reproduction and supplied regression reject without state changes. |
| PostgreSQL ownership used as physical termination proof | Recovery-required PostgreSQL calls are refused before mutation. The provided proxy regression checks this; live PostgreSQL was not tested. |
| Global reclaim changes foreign work or cleanup | Removed. Cleanup reservations are inserted only for exact owned work IDs and unreleased leases. Foreign expired and stale-cleanup tests pass. |
| Existing cancellation reason overwritten | Existing batch and per-work reasons are preserved. Cancellation and idempotence tests pass. |
| Missing resource leases strand running work | After proof, running claims without remaining leases are explicitly acknowledged as cancelled. Independent recheck admits same-video retry and confirms a no-op second pass. |

Quarantined orphaned work with released leases does not itself block a new same-video claim. The prior isolated matrix verified orphaned, ordinary running, terminal-with-unexpired-unreleased-lease, and missing-lease states; all admitted retry after recovery and were idempotent. No old schema or migration change is required by the reviewed implementation.

## Latest Verification

- Latest committed-to-disk recovery tests: .venv/Scripts/python.exe -m pytest tests/app/test_ingestion_recovery.py -q -p no:cacheprovider -> 11 passed in 3.34s.
- Six focused existing startup, durable cancellation, shutdown ownership, expiry-only retention, all-resource revocation, and termination acknowledgement tests -> 6 passed in 1.72s.
- Initial run during concurrent test editing found one misplaced assertion referencing undefined app/before in the boot-probe unit test. The author moved it back to the cancellation/idempotence test; the subsequent 11-test run passes. This is closed, not an outstanding finding.
- Independent nine-case temporary SQLite matrix with the real JobManager file lock and mocked boot response: each of work.created_at, work.expires_at, and lease.expires_at was independently the maximum activity value. Same-boot and equal-boundary cases rejected startup, released the manager lock, and preserved every database table exactly. Later-boot cases cancelled the abandoned work, released capacity, retained existing cancellation reasons and app flags, and produced unchanged full snapshots on a second recovery.
- Independent Windows probe checks: nonzero exit, malformed/empty output, future boot, OSError, and timeout all rejected release. Mocked Linux /proc/stat checks accepted a strictly later boot and rejected equality or missing btime.
- Previously verified SQL bridge translation is not live PostgreSQL execution. XIHE_TEST_POSTGRES_URL is not configured. The current recovery path refuses PostgreSQL recovery-required work by design.
- No full suite, production database query, production process inspection, service restart, schema edit, or model/network smoke was performed.

Recommended retained regression coverage: add the full-snapshot same-boot/equal-boundary startup test to the repository, then parameterize the three activity fields and a later-boot success/idempotence case. This behavior passed the independent bounded check, so the missing permanent test is a coverage recommendation rather than a newly demonstrated implementation defect. Keep unknown/future/probe-error cases covered as well.

Reviewed SHA-256 fingerprints:

- app/ingestion_recovery.py: D8F846B796770E258AFC7040FD0A0A1D82DE0C997E8E31D3600F69AB50D85AEB
- tests/app/test_ingestion_recovery.py: 7F9C165B44A00E9A09FC79A66F3BCC4835B7B18937E4C813E49BF3C9A01EAEEF

## Legacy Incident And Verdict

The stated abandoned lease on October 17, 2026 and host boot on October 19, 2026 are user-supplied facts, not independently verified production evidence. They support recovery only if October 19 is strictly later than the maximum of every selected work/lease activity timestamp, all selected work belongs to this same host's local SQLite execution history, exclusive ownership is acquired, and all existing scope checks pass. A single old lease date is not sufficient if another selected work or historical lease carries a later timestamp. This review does not authorize or perform live recovery.

The code inspection found no durable historical executable path, PID/start-time identity, or command receipt in the reviewed launch paths. The subprocess wrappers retain commands/results in memory and temporary streams; revision provenance contains an ffprobe version rather than executable identity, and operational telemetry contains aggregate timings. No production artifacts were inspected. The later-boot design avoids inventing those missing identities.

Spec verdict: satisfies the reviewed startup-only recovery contract within the documented local-host boundary, with conservative failure when media termination cannot be proven. Mixed/foreign work, cancellation state, histories, PostgreSQL safety, and old schemas remain protected in the bounded checks.

Quality verdict: acceptable within that scope; retain the recommended boot-boundary snapshot regressions. No remaining blocking finding from this targeted review. Production incident recovery and the broader performance/telemetry changes remain outside this verdict.
