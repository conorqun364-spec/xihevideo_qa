# Compact Timestamps: One-Incident Recovery Evidence

Date: 2026-10-24. Evidence record ID: `compact-timestamps-incident-recovery-20261024`. Scope: job `1a6564167f1645e28dd0f29d06f387bb` only.

Current verdict after helper rereview: the observed callback/media completion chain supports a narrowly scoped offline maintenance receipt, subject to the identity and custody constraints below. The updated helper closes the exact batch identity finding and the history/evidence-binding review items; no new blocking defect was identified within the parent's continuously held canonical-lock workflow. General boot-only startup recovery must remain unchanged. The initial findings below are retained as history and superseded by the final addendum. This report is evidence and review guidance; it is not a claim that recovery, compaction, backups, or swap has completed.

The reviewer performed source inspection, bounded read-only process/file inspection, and SQLite reads using `mode=ro` plus `PRAGMA query_only=ON`. The only file written by the reviewer for this handoff is this report. The recovery script was parsed, not executed. No candidate existed at the final check.

## Observed Evidence

| ID | Observation | Identity / time |
| --- | --- | --- |
| E1 | Original process alive, no enumerated descendants, no enumerated ffmpeg.exe/ffprobe.exe processes | PID 73912; parent 30816; created 2026-10-24T17:28:40.586479+08:00. Rechecked at 20:02:19.4265424 and 20:05:18.5103769 +08:00. |
| E2 | Original server identity | Executable `C:/Users/hl/AppData/Roaming/uv/python/cpython-3.11.14-windows-x86_64-none/python.exe`; command invokes `E:/code/my/_code/xihevideo_causal_qa/.venv/Scripts/xihevideo.exe serve --port 8765`. |
| E3 | Incident app job terminal and no active application jobs | At 2026-10-24T12:06:00.961084+00:00: failed / database_unavailable; updated_at 09:50:52.323282+00:00; retryable=1; cancel_requested=0; progress=0.1; active pending/running app count=0. |
| E4 | Persisted telemetry passes existing read_telemetry validation | stage=failed, complete=true, elapsed_ms=132978.738; ingestion.total=132859 ms; ingestion.preprocessing=128125 ms; media.process count=3, total=10359 ms. Hash below. |
| E5 | Extraction had returned before later preprocessing persistence | Revision-specific preprocessing job created at 09:50:46.498085+00:00, updated at 09:50:52.022454+00:00; scan manifest persisted at 09:50:51.924390+00:00; 1,882 original PTS mapping rows. |
| E6 | Temporary workspace absent | `E:/code/my/_code/xihevideo_causal_qa/data/work` had no child directories at the reviewer checks. This corroborates teardown; it is not standalone process-termination proof. |
| E7 | Incident log matches callback/cleanup failure | 6,815 bytes; server startup names PID 73912; SQLite BEGIN IMMEDIATE contention; collected task exception during asyncio.run shutdown; then Background job failed: database_unavailable. Hash below. |
| E8 | Original process stopped, service listener absent | Reviewer independently observed PID 73912 absent and no port-8765 listener at 2026-10-24T20:08:27.0410742+08:00. |

Parent-reported maintenance observation: at approximately 20:06:00 +08:00, jobs=0, children=0, media processes=0; the existing verified `scripts/stop.ps1` terminated original PID 73912. A separate maintenance session acquired the canonical application file lock and began backing up original metadata and vectors. The reviewer verified subsequent process/listener absence, but did not independently establish the lock-holder identity or backup completion/digests. Those must be added to the execution record.

The stop is **process termination, not graceful application shutdown**. `stop.ps1` checks listener ownership and rechecks process creation time/command line before `Stop-Process`; it does not itself prove worker drain, acquire the maintenance lock, or wait for all descendants. Drain evidence here precedes the stop and is specific to this already-completed callback. PID absence must be verified separately, as above.

## Why This Incident Supports A Receipt

The reviewed `app/ingestion.py:299-309` calls `asyncio.run()` inside a TemporaryDirectory context. Stage work runs through `asyncio.to_thread` and its cancellation adapter waits for the thread result (`:384-400`). Python 3.11.14's Runner.close awaits task cancellation, async-generator shutdown, and default-executor shutdown; the latter invokes executor.shutdown(wait=True). The app terminal write follows callback unwinding in `app/jobs.py:408-419`.

The stronger direct-child evidence is the persisted preprocessing job and scan manifest, rather than telemetry alone. `app/preprocessing_adapter.py:192-208` calls extract() before constructing/running the preprocessing pipeline. extract() obtains run_process's result and checks its return code before continuing (`:134-145`). `_run_process` observes exit on its normal path and terminates/waits, with kill/wait fallback, on its cleanup path (`:48-73`). Earlier ffprobe calls also return synchronously before mapping/pipeline work. E5 therefore establishes that extraction progressed past the direct subprocess's successful completion in this incident.

The log's `unhandled exception during asyncio.run() shutdown` is produced by `_cancel_all_tasks` after gathering tasks with return_exceptions=True. It reports the SQLite exception from the coroutine finalizer; it is not evidence that default-executor shutdown was skipped. Persisted complete telemetry and the later app terminal record corroborate completion of this unwind.

The parent identifies this process as using the reviewed callback and direct FFmpeg/ffprobe executables. The three core source modification times precede process creation: ingestion.py 17:18:07, preprocessing_adapter.py 17:12:36, jobs.py 17:27:50 +08:00. Source hashes below bind the reviewed bytes; file times alone do not authenticate loaded modules or historical executable configuration. No historical PID/executable receipt was found. If the parent cannot retain the known deployed-version and direct-executable provenance, do not issue this receipt merely from complete=true or today's empty process list. Arbitrary wrappers that detach descendants are outside this evidence chain.

## Exact Target And Precondition

Original database: `C:/Users/hl/AppData/Local/XiheVideo/causal-qa-20261012/application.sqlite3`.

Canonical lock: `C:/Users/hl/AppData/Local/XiheVideo/causal-qa-20261012/application.sqlite3.jobs.lock`, first byte, held by the designated maintenance session throughout candidate recovery and replacement. A lock beside the candidate is not a substitute.

Candidate planned by the parent: `E:/code/my/_code/xihevideo_causal_qa/data/compact-metadata-20261024.sqlite3`. The reviewer did not create, validate, or modify it. Original metadata and vectors backups must be complete and identified before any replacement. Compaction verification belongs to the parent/compactor and must precede this recovery step.

| Identity | Required value |
| --- | --- |
| App job | `1a6564167f1645e28dd0f29d06f387bb` |
| Video | `fcce03f7d82243a287d9cfc64e3172d4` |
| Batch | `ingest-1a6564167f1645e28dd0f29d06f387bb` |
| Batch request digest | `sha256:8db87227ce91f2fdb264124ec949f47491180e6ce8faedb1d59aa23f980b6b87` |
| Revision | `revision-916bfb245fab1e583b115ff8` |
| Timeline | `timeline-9b67704150e7fa5654b97522` |
| Source checksum | `sha256:c1e83ab94d148701d929e350d1def346d6df1dcc4274094e71c8cf48143dd9c4` |
| Scope | tenant=local, organization=local, provenance contains application:ingestion:v1, stage_version=application-v1 |
| Running claim owner | `scheduler-7f9e7be28ead48bcb85b7f6926d17a22` |
| Running claim fence / attempt / version | `1 / 1 / 1` |
| Sole open lease | `lease-6dbc88ac4a9b48fa815b136a68365669` |
| Lease resource / capacity / owner / fence | ffmpeg / 1 / same exact owner / 1 |
| Cleanup | revocation_pending; started_at=1792835502.543414; heartbeat_at=1792835502.543414; no confirmation_ref or confirmed_at |

Exact four-member work set, with no membership in another batch:

| Stage | Work ID | Before recovery |
| --- | --- | --- |
| preprocessing | `work-0bc80508dfe77053597c55f9de8c2664f0c6944b131f31e8758765cf29daba7c` | running; owner/fence/attempt/version above |
| captions | `work-1e1b0d56e9f1c6192910799eca5724bc63472c909619316afe869d92d2a8aa6e` | pending; owner NULL; fence/attempt/version=0 |
| transcription | `work-302082e67920d368718e0aa6bc253c4161888f1d2834f906ae105dbd4a30a312` | pending; owner NULL; fence/attempt/version=0 |
| indexing | `work-321825fe811b18f0edc56af3c6c20b269f44ac3511655ad7cf97edd2bb0a6159` | pending; owner NULL; fence/attempt/version=0 |

All four cancel_reason values and the batch cancel_reason are NULL in the observation. The pending three have no leases or events. The target has one existing claimed event, three dependencies, zero scheduler checkpoints, and one staging publication (scope digest `sha256:c9cac3f8d1fb180da120c9ca6f5e35ccc832cd84c37d689f2e9a3cbb6872b176`, reason NULL). Preserve these histories and publication state; do not publish ready or reset the failed app job.

## One-Off Script Review

Reviewed `data/recover-compacted-incident.py`, SHA-256 `bf3019279341f873edfff113f3c6f1899a170aead2decbbd2d4f4e4e3e06d81d`. AST parsing passed. The script was not imported or run; its top-level body mutates the candidate.

1. **[P2] Complete the exact identity preflight before execution.** Lines 46-58 require four stages, shared local/video/application labels, and the exact running ID/fence, but do not require the three observed pending work IDs, the original batch request digest, or batch cancel_reason=NULL. Different pending contracts with the same stages can pass, and request_cancel would overwrite an existing batch reason. Require the exact set/digest/state above, preferably the recorded target snapshot as well. This check can be performed by the parent's enforced preflight or added to the one-off script; it is not a request to change general recovery.

2. **Lock ownership is an external custody requirement.** Lines 31-38 interpret any OSError from a competing lock attempt as success. That only observes inability to acquire, not which process holds the lock or whether the error denotes contention. The helper releases its file handle before writing and does not retain ownership itself. The parent must keep its already-acquired canonical lock alive, record its holder/session, and abort if ownership is lost. Do not treat this helper as independently proving exclusive maintenance or safe to run while the server is alive.

3. **A failed postcheck leaves a partially modified candidate.** BatchRepository commits each transaction; the outer sqlite3 connection context does not undo prior request_cancel or revocation commits. An exception, failed comparison, or incomplete run means no swap and no assumption of rollback. Recreate/revalidate the disposable candidate from the verified pre-recovery artifact before retrying. The script intentionally is not rerunnable after success because its guards require the original running/open-lease state.

4. **Compare the allowed delta, including target histories.** unaffected_snapshot excludes every row matching the target batch/work/lease, including target dependencies, old events, publications, and checkpoints. Its all-app_jobs comparison and unrelated-scheduler comparison are useful, but do not establish preservation of excluded target histories. Require the exact delta below and compare all other scheduler rows against the candidate's pre-recovery state; compare the pre-recovery scheduler/app state against the original backup to establish compaction preserved them.

5. **Evidence reference and invocation.** The script checks only that this report exists, and binds the telemetry hash in evidence_ref. Freeze/hash this finalized report and retain its hash in the parent's maintenance execution record or receipt reference before running. The hashes, stop observation, known code/executable provenance, lock custody, and backup/candidate identities belong to that record. Run without Python optimization/PYTHONOPTIMIZE because the helper uses assert for safety preconditions. A different report file or disabled assertions must not silently authorize recovery.

The call order itself is correct for the observed batch: request_cancel creates/updates cleanup reservation and cancels its pending members; confirm_lease_revocation binds lease ID, owner, fence, and fresh confirmation time, records the evidence, releases the sole resource, then terminalizes the running work as cancelled. It does not infer termination from expiry. Existing code protects an already confirmed cleanup receipt from being overwritten by _finish. No direct UPDATE release shortcut or general reclaim call is required.

## Receipt And Allowed Delta

The proposed authority ID is `offline-observed-application-drain`. The existing reference is `compact-timestamps-incident-recovery-20261024;telemetry-sha256:0a66837238a74777db4d7f9377a495e75042ed625755ee454d04571c38bac8e9`; bind the report hash in the associated immutable execution record as described above. Its scope is only the exact lease/work/owner/fence in this report, not any other same-boot abandoned work.

Issue confirmed_at freshly after the cleanup reservation/revalidation, not at the earlier telemetry or process-observation time. The authority must refuse any changed identity or loss of the maintenance preconditions. Retain the original expiry values as history; expiry is not the authority's evidence.

Expected changes from the existing APIs:

- One target batch cancel_reason becomes failed_callback_drained.
- Three pending target works become cancelled with that reason and version increment; the running target work becomes cancelled with owner/expires_at cleared and the normal version increments.
- The exact lease release_reason becomes revocation_confirmed, and its cleanup row becomes confirmed with the serialized exact receipt.
- One normal finished event is appended for the running claim. Existing claimed event content/delivery state remains unchanged.
- Every app_jobs row remains identical, including the failed incident's error, retryable flag, cancellation flag, and timestamps. Target membership, dependencies, checkpoints, publications, work payload/identity, scheduler limits/fairness, all unrelated scheduler rows, and other application records remain unchanged by recovery.

After those comparisons, require zero open leases for this incident, valid integrity_check/foreign_key_check, and verified candidate close/SQLite sidecar handling before the parent swaps the candidate. The source/vectors backup and replacement procedure are separate from this receipt. Do not run normal JobManager.start against the stale candidate before this step: boot-only recovery will correctly refuse its same-boot media claim.

## Evidence References And Hashes

All paths below are absolute when expanded against repository root `E:/code/my/_code/xihevideo_causal_qa`. These hashes describe the bytes read by the reviewer, not a new signed deployment attestation.

| Artifact | SHA-256 |
| --- | --- |
| `C:/Users/hl/AppData/Local/XiheVideo/causal-qa-20261012/analysis-metrics/1a6564167f1645e28dd0f29d06f387bb.json` | `0a66837238a74777db4d7f9377a495e75042ed625755ee454d04571c38bac8e9` |
| `data/server-ingestion-performance-20261024-172837.stderr.log` (6,815 bytes) | `145ea5a20e7ce84839f2a85f19b974b81ff89fc9258c529bff91fde21551a66e` |
| `src/xihevideo_causal_qa/app/ingestion.py` | `b5ffd56236a305f9d80540d70ad627871f461acccb7a5d66d5056177272d96d5` |
| `src/xihevideo_causal_qa/app/preprocessing_adapter.py` | `55700a13b4be7251ef1d05cf6dbb550c99c0d394bf7b529cb0d036c9b612a793` |
| `src/xihevideo_causal_qa/app/media.py` | `fa00c2fccdac5bff227626fc944edee6fc8a894660dab1e98905a4aee939cb24` |
| `src/xihevideo_causal_qa/app/jobs.py` | `367dec9ed47e5e30e5470681709ab8a26ef4a9253fa419d2af0ca2cb31964f7e` |
| `src/xihevideo_causal_qa/app/telemetry.py` | `5c0680415f074586f60af68333f6e007d8b60a19ae8c0cd1a4fe85b74a4f7e91` |
| `src/xihevideo_causal_qa/batch/repository.py` | `682e91d366d4f35b49f3b8525a4e8b749e9332d5ecfd6573e21836b845f706e0` |
| `src/xihevideo_causal_qa/batch/lease.py` | `806d7e650fdf45fa97a51a03855a62e29e6a0ed183f4d6af8c49c2621e252dfa` |
| `scripts/stop.ps1` | `3dde2450042652ac7476ee049c7e572cf31972810906900aab9011b68b1a9166` |
| Python 3.11.14 `Lib/asyncio/runners.py` under the E2 runtime directory | `0f11dcd59cd7f9e24a092d55dd1e7037288f3a524da53e882114b11326de21dd` |
| Python 3.11.14 `Lib/asyncio/base_events.py` under the E2 runtime directory | `cc9ac9cf0cea307701991c275fda4d972228f6d174451ffa116800fb0fb856ca` |

Target-state fingerprint at E3: `38ecb118f11205654ed9b3ee4fb608db2402b4cc06d3c0e0e0d2f11c467d127b`. This is not a whole-database hash. It hashes ASCII JSON using sort_keys=True, separators=(',', ':'), ensure_ascii=True over a dictionary of raw row dictionaries, preserving payload strings as stored. Keys and selection/order are: app_jobs by exact job; scheduler_batches by exact batch; scheduler_work by target membership ordered by work_id; scheduler_batch_items for every target work across all batches ordered by batch_id/work_id; scheduler_leases ordered by lease_id; scheduler_lease_cleanup ordered by lease_id; scheduler_events ordered by sequence; scheduler_publications ordered by scope_digest; scheduler_dependencies ordered by work_id/dependency_id; scheduler_checkpoints ordered by sequence. All selections except the cross-batch membership check are for the exact batch. Counts respectively: 1, 1, 4, 4, 1, 1, 1, 1, 3, 0. The fingerprint was acquired in one read transaction and can be reproduced before candidate recovery.

Parent execution record still required: stopped-process verification and stop method; lock-holder identity/lifetime; completed original metadata and vectors backup paths/digests; verified compactor output identity; exact preflight; report/script hashes actually used; receipt and postcheck output; candidate/swap outcome. None of those future execution outcomes is certified by this read-only report.

## Final Helper Rereview Addendum

Reviewed helper: `E:/code/my/_code/xihevideo_causal_qa/data/recover-compacted-incident.py`, SHA-256 `4f436733508cd790de06640ef2bfce2b9ce2dfabc45db505350cbcfe376f94e3`. This supersedes the earlier helper hash and line references for the initial script review. The reviewer read the full revised helper, checked its calls against the existing BatchRepository implementation, parsed its AST, and compiled it in memory without execution. Static verification confirmed all four expected work-ID literals, the exact batch request digest, and an explicit optimization-mode rejection. The helper was not imported or executed, and the reviewer did not open the candidate or interact with the lock-holder/compactor sessions.

Closed review items:

| Initial item | Revised evidence | Disposition |
| --- | --- | --- |
| P2 exact batch identity preflight | Lines 50-60 require the exact four-member ID set, original request_digest, and NULL batch cancel_reason; lines 62-75 retain scope, exclusive membership, expected statuses, per-work NULL cancellation, and exact running claim/lease owner/fence/attempt checks. | Closed. |
| Protected target histories omitted from comparison | Lines 93-96 and 112-114 compare complete membership, dependency, checkpoint, publication, config and fairness tables, preserve the full existing events prefix, and require exactly one appended event. | Closed for the reviewed API flow. |
| Allowed target work/batch delta | Lines 115-121 compare immutable work-row fields, constrain mutable columns, require the cancellation reason, and allow only cancel_reason to change in the batch row. All four terminal statuses and all app job records are independently checked. | Closed for the reviewed API flow. |
| Report evidence binding and optimized execution | Lines 16-17 explicitly reject optimized Python. Lines 29 and 103-107 bind the actual report SHA-256 plus the pinned telemetry SHA-256 into the exact lease/owner/fence receipt. The successful output also reports both hashes. | Closed. |

The revised cancellation/confirmation order remains appropriate: the exact batch is cancelled first, the exact cleanup reservation is then confirmed with a fresh authority receipt, and existing scheduler methods preserve the confirmed receipt and append the running work's terminal event. No generic reclaim or boot-proof bypass was added. These checks do not assert that recovery has already succeeded; they are evaluated when the parent eventually runs the helper on the verified candidate.

Remaining operational constraints are unchanged, not new script findings:

- The competing-lock probe at lines 35-42 cannot independently identify its owner. Parent reports canonical-lock session **46252** continuously held and verified alive; maintain that custody through compactor completion, preflight, recovery, checks and replacement. The helper is not independently safe outside this coordinated workflow.
- Parent reports compactor session **19332** is still copying the backup and no recovery has occurred. Do not start recovery against an incomplete or concurrently written candidate. Require verified compaction completion and the original-to-candidate scheduler/app comparison first. Backup completion, paths, and digests remain execution-record requirements.
- Repository operations commit individually. Any failure after mutation means the candidate is ineligible for swap and must be recreated/revalidated before retry; neither an outer connection context nor a failed assertion rolls back all previous commits.
- The historical process stop remains the verified `stop.ps1` termination of PID 73912, not a graceful shutdown claim. The reviewer already independently observed that PID and listener absent; the newly reported continuous-lock and compactor-session status was supplied by the parent, not independently polled here.
- Freeze this final report before helper execution and preserve the exact bytes addressed by the receipt's runtime report hash. Do not edit that evidence artifact after confirmation without retaining the referenced version. The helper intentionally hashes the finalized report at runtime, avoiding a self-referential fixed hash inside this document.

Rereview verdict: the requested helper findings are closed; no additional blocking defect found in this narrow static review under the stated maintenance custody and candidate-validation requirements. Only this report was edited. No database mutation, script execution, candidate swap, or general recovery-code change was performed by the reviewer.
