# Query latency optimization implementation plan

Approved design: reports/query-optimization-proposal-20261108.md.

Goal: remove full-caption model localization from the common retrieval path and replace repeated sequential verification with bounded, attributable batches.

Constraints: preserve the dirty checkout (baseline in data/query-optimization-20261108/baseline); do not commit unrelated changes. Preserve full-span 3 FPS ingestion, source PTS, independent visual verification, exact scope and immutable audit identities, cancellation, deterministic ordered publication and honest partial coverage. Keep a per-query frozen legacy switch. No production restart during active jobs.

- [x] Task 1: Add regressions for retrieval-first query execution and legal controller transitions; implement explicit frozen retrieval policy with legacy false default, query-only retrieval first for ordinary temporal/general queries, bounded localization fallback only if required. Retain all/first/causal coverage constraints.
- [x] Task 2: Split visual verification into owner-thread preparation/parsing and network-only batch requests. Limit four candidates/eight unique images per batch, two service-wide requests in flight, validate every candidate's source IDs independently, preserve good siblings after failures. Cover cancellation, duplicate/missing responses, threads, malformed IDs and gaps with tests.
- [x] Task 3: Add an audited canonical batch-verification tool and independently validated per-candidate results. Schedule before execution, never manufacture failed localization to skip phases. Integrate settings and query service without changing original source evidence. Avoid broad-span candidates that cannot be verified from selected frames; diversify overview candidates across time.
- [x] Task 4: Add per-model-call timing/error diagnostics and per-query request deadline propagation; only network calls run on worker threads. Bound retries and leave precise error evidence. Verify partial failures do not overwrite valid source-confirmed answers.
- [x] Task 5: Run affected app/causal/runtime/retrieval tests; obtain independent review, resolve findings; pilot old versus new on the same real video and unchanged model configuration. Validate citations, original evidence count, source identity, historical queries and no active job interruptions. Save measured results and limitations. Completed2074 Python tests,43 frontend tests,104 final batch regressions; deployed on8766 only while idle; live UI query60.4seconds with source-reference playback. Results and unsuccessful model responses are retained in reports/query-optimization-20261108.md.

Acceptance limit: the first implementation and pilot/deployment verification are complete. The proposal's full six-question-by-three-repetition old/new statistical matrix was not completed; no overall median, P95, or non-regression success-rate claim is made. Model-response stability and OCR ambiguity remain documented limitations.

Execution: test-first (demonstrate failures before production edits), owner-scoped edits with parallel independent modules, integrated checks and independent review. Update this checklist at major phases only.
