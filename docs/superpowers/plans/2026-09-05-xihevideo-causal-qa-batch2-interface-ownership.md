# XiheVideo Causal QA Batch 2 Interface Ownership

**Date:** 2026-09-05

**Baseline repository:** `E:\code\my\_code\xihevideo_causal_qa`

This document is authoritative for the interfaces shared by the parallel Phase 1,
Phase 3A, and Phase 4A branches. It supplements the migration ownership document
and resolves duplicate ownership in the imported phase plans.

## Frozen Baseline

- The immutable Batch 2 baseline is the annotated tag
  `batch2-phase0-baseline-v1`. The tag must never be moved or reused; a Phase 0
  contract change requires a new reviewed tag with an incremented suffix.
- Phase 1, Phase 3A, and Phase 4A worktrees must resolve that tag to the same
  commit before implementation begins and record the resolved commit in their
  phase verification report.
- Phase 0 owns `src\xihevideo_causal_qa\runtime\errors.py` and freezes every
  Batch 2 error code before worktrees are created. Phase 1, Phase 3A, and Phase
  4A must not modify `runtime\errors.py`.
- Phase 0 owns `src\xihevideo_causal_qa\storage\artifact_contracts.py` with
  `ArtifactRef`, `ArtifactLease`, `CleanupReport`, `ArtifactStorePort`,
  `ArtifactRetentionSnapshot`, and `ArtifactRetentionReader`. Parallel phases
  import these types and do not redefine them.
- Phase 0 owns
  `src\xihevideo_causal_qa\tools\causal\invocation_contracts.py` with
  `FacadeInvocationRequest`, `FacadeInvocationOutcome`, and `FacadeInvoker`.
  Phase 1 implements the single-call facade side and Phase 4A consumes the port;
  neither parallel branch changes the shared DTOs.
- Phase 0 owns `Phase0AuthorityRoot`. Query-scoped localization, occurrence,
  coverage, verifier, and absence-proof authorities are root-issued capabilities;
  Batch 2 branches must not directly construct leaf authority classes or create a
  second issuance root inside a facade/runtime handler.
- All three branches start from the same reviewed Phase 0 commit. Interface
  changes require a new baseline commit and a fresh review before branch work
  resumes.

## Tool Execution Boundary

**Phase 1 facade invocation** owns one typed invocation in
`tools\causal\facade_executor.py`: canonical alias resolution, trusted context
injection, phase/ACL/input validation, one handler call, and output schema
validation. It returns a typed attempt outcome and never retries, owns a
deadline, writes a durable terminal, or changes causal phase/sufficiency state.

**Phase 4A runtime lifecycle** owns `runtime\tool_executor.py`: pending and
running ledger entries, timeout, retry policy, cancellation, attempt IDs,
resource leases, and exactly one durable terminal. It calls a `FacadeInvoker`
port once per attempt. It cannot bypass `CausalTransitionController`, mint a
`SufficiencyReceipt`, or publish an answer.

Phase 1 owns facade DTOs in `tools\causal\contracts.py`, including localization,
verification, boundary, temporal-search, causal-evidence, and sufficiency
proposal results. Phase 3C later converts verified DTOs into canonical persisted
evidence/occurrence records. A Phase 1 sufficiency result is only a proposal;
the Phase 0 controller remains the only issuer of a sufficient receipt.

## Media Identity Boundary

Phase 3A imports Phase 0 `OriginalVideoRevision`, `ScopeContext`,
`ProcessingPolicySnapshot`, and `GlobalTimeSpan`. It does not redefine their
fields. Phase 3A owns `MediaRevisionRecord`, `PhysicalSegment`,
`OriginalPtsMapping`, `AnalysisWindowMapping`, and local-time mapping types.
Lifecycle status is repository metadata and is not part of immutable revision
identity. Repository uniqueness is scoped by tenant and organization.

## Artifact Boundary

Phase 3A implements `ArtifactStorePort`, object deletion, lease persistence, and
artifact GC. It is the only Batch 2 phase that deletes artifact bytes. Phase 4A
stores `ArtifactRef` values in ledger/transcript records and acquires/releases
`ArtifactLease` through the injected port; it does not own artifact byte
deletion or GC. Phase 1 may return artifact references but does not persist or
delete them.

## Run Creation Order

The only legal creation sequence is:

`reserve_run_identity → QueryRequest → QuerySnapshot → AgentRun`

Phase 4A reserves a new `run_id`, injects it into `QueryRequest`, builds one
frozen `QuerySnapshot`, and then creates `AgentRun` with the same ID. Read-only
replay uses the persisted snapshot. Reexecute reserves a new ID and builds a new
snapshot with lineage to the old run; it never reuses or mutates the old one.

## Parallel Merge Gates

- Phase 1 has no migration.
- Phase 3A owns only `0002_media_timeline.sql`.
- Phase 4A owns only `0003_agent_runtime.sql`; its branch database is disposable
  because `0002` is absent until merge. `0003` must be independently applicable
  after `0001`: it stores media and artifact identities as scalar references and
  must not declare foreign keys to tables owned by `0002`.
- Merge order is Phase 1, Phase 3A, then Phase 4A. After merge, migration tests
  must run from a clean database in lexical order `0001`, `0002`, `0003`.
- Phase-local tests may use ports/fixtures for sibling phases. Cross-phase
  integration is a separate post-merge gate and must not cause parallel branches
  to edit each other's files.
