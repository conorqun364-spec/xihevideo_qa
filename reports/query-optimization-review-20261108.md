# Query optimization review — 2026-11-08

Independent integration review completed by the existing query_model_diagnostics
reviewer. No blocking findings remained after the corrections below.

- Retrieval-first uses explicit state transitions and frozen policy, rather than
  manufacturing a localization failure. Legacy queries retain replay identity.
- Batch children retain independent candidate and target-evidence validation.
  Network workers do not access the owner SQLite connection. Publication is in
  the scheduled order; cancellation/deadlines prevent new dispatches.
- Historical built-in agent definition 1.0.0 remains immutable; the changed
  capabilities are introduced as 1.1.0.
- Bulk evidence-reference registration keeps source validation, deterministic
  identities, idempotency, and transaction rollback.
- Strict first/all/causal paths retain their original timeout policy. Regression
  tests demonstrated 14 failures before sharing the eligibility predicate, then
  91 relevant tests passed after the fix.
- Final answer prompt version grounded-answer-v2 forbids inferring onset or
  uninterrupted presence from sparse samples. Overview coverage derives only
  from verified visual samples, reports missing temporal thirds, and never
  declares complete scene coverage.
- The optimized launcher preserves ingestion settings, refuses occupied ports
  via the existing launcher, and supports a legacy-flow rollback option.

Additional review validation: 22 answer-generation/storage tests passed;
PowerShell syntax passed; nonzero-span, missing-ending, and ASR-only coverage
checks produced the expected limitations. Wording compliance remains
prompt-based; it is not a semantic proof that every sentence is correct.

The batch-provider reviewer also verified 174 tests with one host-capability
skip after adding closed validation reason codes. These classifications do not
relax acceptance. Earlier malformed model responses were not retained, so their
precise cause cannot retrospectively be identified; no unsupported ID repair or
reference substitution was added.

Subsequent isolated iteration8 captured a concrete failure: model results
omitted candidate_id, and some absent-target results returned only candidate_id.
The single-candidate schema appended inside the batch prompt conflicted with its
outer identity instruction. The batch prompt now declares the complete item
schema including candidate_id and requires all fields for every result status.
Strict missing-ID/field rejection remains unchanged. Parent final subset:
104 passed; provider quality/contract subset:119 passed.
