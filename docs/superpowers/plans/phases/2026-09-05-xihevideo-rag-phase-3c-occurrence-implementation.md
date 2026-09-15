# Phase 3C：多模态证据与 EventOccurrence 聚合实施计划

> **Standalone implementation override:** 本阶段在 `E:\code\my\_code\xihevideo_causal_qa` 内实施；旧 XiheVideo/XiHeRAG 仓库保持只读。
>
> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将帧、音频、ASR、OCR、动作、对象、轨迹和声音模型的输出统一投影为可追踪的 `EvidenceSpan`/`ActionObservation`，通过确定性去重、complete-link/medoid 聚类和版本化 merge profile 生成 fresh `EventOccurrence`，供 Phase 2 验证与因果控制器读取。

**Architecture:** provider 只产生 append-only 原始观察和证据 artifact；`EvidenceProjector` 负责 schema、来源和全局 PTS 映射；`OccurrenceAggregator` 先折叠同源重复，再执行 pairwise hard gate、complete-link/medoid 和可回放决策；Verifier 只写事实状态，BoundaryRefiner 只写时间边界；`EventOccurrence` 与 `CanonicalEvent` 分层，回放/重复剪辑保留多个媒体 occurrence。

**Tech Stack:** Python、XiheVideo provider/tool contracts、PostgreSQL repository、对象存储 evidence artifact、Phase 3A PTS mapper、Phase 3B FrameSelection/AnalysisWindow、pytest。

## Global Constraints

- 每条 observation 必须绑定 `video_id`、source checksum、revision、timeline、PTS mapping、source artifact、model/version 和 provenance。
- `ActionObservation` append-only；重试不得覆盖原始观察或丢失成员 lineage。
- 所有事件范围使用原视频全局半开区间 `[start_ms, end_ms)`；local time 映射失败的观察不能进入聚类。
- 同一根证据/重叠 window 的重复只折叠成员关系，不删除原始 observation。
- 连续动作跨任意数量 shard 只能形成一个 occurrence；同类独立动作和不同主体动作必须保持多个 occurrence。
- 完全禁止简单 connected-component 桥接；使用 complete-link 或 medoid，并保存每个 pairwise decision。
- `verify_candidate` 不能改写时间；`refine_span_boundary` 不能改写语义、主体或事实状态。
- embedding/retrieval score、模型 confidence、motion peak 和 shard ID 不能直接生成 confirmed fact。
- provider unavailable、partial、stale、invalid、unresolved 不能被渲染为 `event_absent`。
- 本阶段不实现统一 ReAct、最终答案 renderer、Milvus 向量或 Query+Seed 排名。

---

## 阶段边界与依赖

### 阶段目标

1. 建立 `EvidenceSpan`、`ActionObservation`、`VerificationAggregate`、`BoundaryRefinementResult`、`EventOccurrence` 和 `CanonicalEvent` 的稳定契约。
2. 将不同 provider 输出投影为统一的、带全局 PTS 与 artifact lineage 的观察。
3. 实现 root evidence family 去重、不可合并门禁、complete-link/medoid 聚类和决策 trace。
4. 支持事实验证与边界修正的字段分权，并在失败时保留 coarse confirmed occurrence。
5. 通过 occurrence repository、members 表和 stale revision 保证重处理、回放和查询可追踪。

### 非目标

- 不修改 Phase 3A 的时间轴和对象存储权威。
- 不修改 Phase 3B 的扫描、切分、抽帧或峰值算法。
- 不把 provider 的候选 segment 直接作为用户答案。
- 不创建 Milvus、`EmbeddingRecord` 或 `base_index_revision`。
- 不实现 causal ReAct phase controller、`check_causal_sufficiency` 或最终回答渲染；只提供其需要的结构化输入/输出契约。

### 前置依赖

- Phase 3A 已提供 `OriginalVideoRevision`、`AnalysisWindowMapping`、`OriginalPtsMapping`、artifact lease 和 revision read API。
- Phase 3B 已发布 `FrameSelection`、`AnalysisWindow`、`ProcessingShard`、scan/segment provenance。
- Phase 0 已冻结 observation、merge profile、occurrence、canonical event 和状态词汇。
- 现有 provider 输出可能是字典或旧 Event/segment 模型；适配层必须显式标记 source schema/version，不得静默提升为事实。

### Migration ownership

- Phase 3C 独占 `src\xihevideo_causal_qa\migrations\0005_occurrences.sql`。
- occurrence 持久化集中在 `storage\occurrence_repository.py`；不得修改既有 media/runtime/preprocessing repository 或稳定 migration runner。

### Implementation status（2026-09-15）

本计划的 Task 3C.1–3C.7 已实现并通过 events 阶段测试。Phase 3C 与 Phase 2 使用不同的 `EventOccurrence` 类型；`events.query_occurrence_adapter` 负责校验 revision/checksum/timeline 和 `confirmed + fresh` 状态，再请求 root-issued `OccurrenceVerificationAuthority` 签发查询层 occurrence。完整 ReAct、最终答案渲染和向量索引仍不属于本阶段。

## 文件责任地图

| 责任 | Create | Modify | Test |
|---|---|---|---|
| 证据/观察契约 | `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\events\observation.py`、`evidence_projector.py` | `src\xihevideo_causal_qa\services\schema.py` | `tests\events\test_observation_contracts.py`、`test_evidence_projector.py` |
| 去重/聚类 | `src\xihevideo_causal_qa\events\merge_profile.py`、`occurrence_aggregator.py` | `src\xihevideo_causal_qa\storage\occurrence_repository.py` | `tests\events\test_root_evidence_dedupe.py`、`test_occurrence_aggregator.py` |
| EventOccurrence/CanonicalEvent | `src\xihevideo_causal_qa\events\canonical_event.py` | `src\xihevideo_causal_qa\storage\occurrence_repository.py`、`migrations\0005_occurrences.sql` | `tests\events\test_occurrence_repository.py`、`test_replay_occurrences.py` |
| provider 适配 | `src\xihevideo_causal_qa\events\provider_projection.py` | `src\xihevideo_causal_qa\services\video_analysis_service.py` | `tests\events\test_provider_projection.py` |
| 18 项矩阵 | — | — | `tests\events\test_event_occurrence_matrix.py` |

---

### Task 3C.1: 建立 EvidenceSpan、ActionObservation 和验证/边界契约

**Files:**
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\events\observation.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\events\__init__.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\services\schema.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\events\test_observation_contracts.py`

**Interfaces:**
- `EvidenceSpan.from_artifact(artifact: EvidenceArtifact, mapping: AnalysisWindowMapping) -> EvidenceSpan`
- `ActionObservation.from_provider(payload: Mapping[str, Any], context: ObservationContext) -> ActionObservation`
- `ActionObservation.validate_fresh(revision: OriginalVideoRevision, mapping: AnalysisWindowMapping) -> None`
- `VerificationAggregate.confirm(observation_ids: Sequence[str], evidence_ids: Sequence[str], coverage: Coverage) -> VerificationAggregate`
- `BoundaryRefinementResult.coarse(original: TimelineRange, reason_code: str) -> BoundaryRefinementResult`

**Data contract:**

```text
ActionObservation:
  observation_id / video_id / original_video_revision_id
  processing_shard_id / analysis_window_id / physical_segment_id?
  action_type / normalized_action_type / action_phase
  subject_refs / object_refs / track_refs
  local_start_ms / local_end_ms
  global_start_ms / global_end_ms
  requested_start_ms / requested_end_ms
  actual_first_pts_ms / actual_last_pts_ms / timeline_origin_ms
  source_timebase / timestamp_mapping_version
  confidence / boundary_precision=coarse
  source_model / model_version
  evidence_refs / root_evidence_family_ids
  timeline_version / source_checksum
  status=observed|unresolved|stale|invalid
  visibility_scope=base_revision|query_overlay
  run_id? / idempotency_key / provenance

VerificationAggregate:
  verification_aggregate_id / verification_status
  action_type / subject_refs / object_refs
  supporting_evidence_ids / contradicting_evidence_ids
  required_fields_coverage / conflict_summary / verifier_model_version

BoundaryRefinementResult:
  original_start_ms / original_end_ms
  refined_start_ms / refined_end_ms
  boundary_precision / temporal_evidence_refs
  refiner_model_version / status / reason_code
```

**Failure/degrade/retry/rollback:** 缺少全局范围、checksum、timeline、mapping version 或 evidence reference 时拒绝写入；provider confidence 为空可以保留 `None`，不能填 0 并当作否定。localizer `no_seed/reject` 和技术失败不生成伪 `excluded` observation。相同 idempotency key 只能复用同一观察。验证失败保持 `unresolved`；边界失败保留原 coarse 范围，不撤销已确认事实。

**Concrete tests:**

- `test_observation_requires_global_half_open_range`。
- `test_observation_rejects_stale_checksum_or_mapping_version`。
- `test_confidence_is_not_event_confidence_or_causal_probability`。
- `test_verifier_contract_cannot_write_start_or_end`。
- `test_refiner_contract_cannot_write_action_or_verification_status`。
- `test_provider_failure_does_not_create_excluded_observation`。

**Steps:**

- [ ] **Step 1: Write the six failing contract tests** and assert rejected field names/reason codes.
- [ ] **Step 2: Run** `pytest tests/events/test_observation_contracts.py -q`; expected: FAIL because contracts are absent.
- [ ] **Step 3: Implement immutable dataclasses, field allowlists, range validation and explicit state transitions.**
- [ ] **Step 4: Run** the test file; expected: PASS with no verifier/refiner field leakage.
- [ ] **Step 5: Commit** `git add src/xihevideo_causal_qa/events/observation.py src/xihevideo_causal_qa/services/schema.py tests/events/test_observation_contracts.py && git commit -m "feat: define evidence and action observation contracts"`。

### Task 3C.2: 实现 EvidenceProjector 和 provider 输出适配

**Files:**
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\events\evidence_projector.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\events\provider_projection.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\services\video_analysis_service.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\events\test_evidence_projector.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\events\test_provider_projection.py`

**Interfaces:**
- `project_evidence(provider_name: str, payload: Mapping[str, Any], context: ProjectionContext) -> tuple[EvidenceSpan, ...]`
- `project_action_observations(payload: Mapping[str, Any], context: ProjectionContext) -> tuple[ActionObservation, ...]`
- `persist_artifact_and_projection(artifact: RawProviderArtifact, projection: ProjectionResult) -> ProjectionCommit`

**Data contract:** Each evidence span stores artifact storage key, source digest, modality (`frame|audio|asr|ocr|action|object|track|sound`), global half-open range, model/schema version, root family seed and projection provenance. Raw provider payload is immutable in object storage; PostgreSQL stores only structured projection and artifact references. Old payload keys such as `candidate_segments` are adapted with `source_schema_version` and cannot bypass mapping validation.

**Failure/degrade/retry/rollback:** Malformed provider payload or unsupported schema yields `projection_invalid` and retains raw artifact for inspection; no observation is published. Artifact upload success followed by DB failure is retryable through the same idempotency key; DB commit failure must not delete the raw artifact. Mapping mismatch marks projection `stale/invalid`. Provider unavailable is distinct from “no detections” and carries `coverage`/error metadata.

**Concrete tests:**

- `test_action_provider_local_times_are_mapped_to_global_pts`。
- `test_asr_ocr_audio_and_frame_evidence_share_common_span_contract`。
- `test_legacy_candidate_segments_are_adapted_without_confirmed_status`。
- `test_malformed_payload_retains_raw_artifact_but_writes_no_observation`。
- `test_provider_unavailable_is_not_empty_detection`。
- `test_projection_retry_is_idempotent_after_db_timeout`。

**Steps:**

- [ ] **Step 1: Build payload fixtures** for action, object/track, OCR, ASR, sound and VLM outputs with local times and source references.
- [ ] **Step 2: Write the six failing tests** using a fake PTS mapper, artifact store and repository.
- [ ] **Step 3: Implement modality adapters, schema version checks, artifact-first persistence and projection idempotency.**
- [ ] **Step 4: Run** `pytest tests/events/test_evidence_projector.py tests/events/test_provider_projection.py -q`; expected: PASS.
- [ ] **Step 5: Commit** `git add src/xihevideo_causal_qa/events/evidence_projector.py src/xihevideo_causal_qa/events/provider_projection.py src/xihevideo_causal_qa/services/video_analysis_service.py tests/events/test_evidence_projector.py tests/events/test_provider_projection.py && git commit -m "feat: project multimodal provider outputs into evidence"`。

### Task 3C.3: 实现 root evidence family 和重叠窗口去重

**Files:**
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\events\evidence_families.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\events\observation.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\storage\occurrence_repository.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\events\test_root_evidence_dedupe.py`

**Interfaces:**
- `derive_root_evidence_family(evidence_refs: Sequence[EvidenceRef]) -> str`
- `fold_duplicate_observations(observations: Sequence[ActionObservation], profile: DedupeProfile) -> DedupeResult`
- `persist_duplicate_members(result: DedupeResult) -> None`

**Data contract:** Dedupe compares source checksum, timeline/revision, root family, shard/window lineage, subject/object/track identity, action/phase, overlap and mapping error. The result contains `canonical_observation_ids`, `duplicate_groups`, `member_observation_ids`, `fold_reason`, and preserved raw IDs. It never deletes or changes the original observation rows.

**Failure/degrade/retry/rollback:** Different revision/checksum, different explicit subject or action, or mapping-invalid members are never folded. Ambiguous identity is `dedupe_unresolved`, not an automatic merge. Re-running with the same observations/profile is idempotent. If a later mapping revision invalidates a member, the dedupe decision becomes stale and is recomputed in a new aggregation revision; historical decisions remain immutable.

**Concrete tests:**

- `test_same_root_family_from_overlapping_windows_folds_members_only`。
- `test_different_subjects_are_not_folded`。
- `test_different_revision_or_checksum_is_not_folded`。
- `test_ambiguous_identity_is_unresolved`。
- `test_raw_observations_remain_queryable_after_fold`。
- `test_dedupe_replay_is_idempotent`。

**Steps:**

- [ ] **Step 1: Write the six failing dedupe tests** with two adjacent overlapping windows and explicit lineage.
- [ ] **Step 2: Run** `pytest tests/events/test_root_evidence_dedupe.py -q`; expected: FAIL because family/dedupe modules are absent.
- [ ] **Step 3: Implement deterministic family derivation, hard identity checks and append-only member relations.**
- [ ] **Step 4: Run** the test file; expected: PASS and original observation count unchanged.
- [ ] **Step 5: Commit** `git add src/xihevideo_causal_qa/events/evidence_families.py src/xihevideo_causal_qa/events/observation.py src/xihevideo_causal_qa/storage/occurrence_repository.py tests/events/test_root_evidence_dedupe.py && git commit -m "feat: fold duplicate observations without deleting lineage"`。

### Task 3C.4: 实现 ActionMergeProfile、hard gate 和 pairwise decision

**Files:**
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\events\merge_profile.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\services\schema.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\events\test_merge_profile.py`

**Interfaces:**
- `load_merge_profile(action_category: str, profile_version: str) -> ActionMergeProfile`
- `pairwise_merge_decision(a: ActionObservation, b: ActionObservation, profile: ActionMergeProfile) -> PairwiseDecision`
- `hard_negative_reasons(a: ActionObservation, b: ActionObservation, profile: ActionMergeProfile) -> tuple[str, ...]`

**Data contract:** Profile contains `max_gap_ms`, `minimum_tiou`, `minimum_containment`, `maximum_merged_duration_ms`, subject/object/trajectory policy, medoid consistency, ambiguity margin, hard cut, lifecycle/state transition and replay policy, required verifier, boundary profile, clustering algorithm and checksum. Thresholds are data, not prompt text; initial POC values are the main plan’s short/continuous/long categories and must be versioned.

**Failure/degrade/retry/rollback:** Missing profile or checksum mismatch stops aggregation with `merge_profile_unavailable`; no default global threshold. Any hard-negative condition (different source/timeline, explicit different subject, terminal/opposite/onset conflict, hard cut without continuity, replay policy rejection, stale/invalid member, duration cap) rejects pair. Unknown continuity is `unresolved`, not merge. Profile changes create a new clustering revision and stale old occurrence revisions; no in-place rewrite.

**Concrete tests:**

- `test_profile_requires_checksum_and_version`。
- `test_different_subject_and_terminal_transition_are_hard_negative`。
- `test_unknown_subject_continuity_is_unresolved_when_required`。
- `test_maximum_duration_prevents_bridge_merge`。
- `test_replay_policy_keeps_media_occurrences_separate`。
- `test_profile_change_creates_new_revision_identity`。

**Steps:**

- [ ] **Step 1: Write profile and pairwise tests** covering short action, continuous action and long state profiles.
- [ ] **Step 2: Run** `pytest tests/events/test_merge_profile.py -q`; expected: FAIL because profile and decision types are absent.
- [ ] **Step 3: Implement profile validation, hard-negative evaluation and deterministic reason ordering.**
- [ ] **Step 4: Run** the test file; expected: PASS with stable decision digests.
- [ ] **Step 5: Commit** `git add src/xihevideo_causal_qa/events/merge_profile.py src/xihevideo_causal_qa/services/schema.py tests/events/test_merge_profile.py && git commit -m "feat: add versioned action merge profiles and hard gates"`。

### Task 3C.5: 实现 complete-link/medoid occurrence 聚类

**Files:**
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\events\occurrence_aggregator.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\events\observation.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\events\test_occurrence_aggregator.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\events\test_bridge_prevention.py`

**Interfaces:**
- `aggregate_occurrences(observations: Sequence[ActionObservation], profile: ActionMergeProfile, clustering_version: str) -> AggregationResult`
- `can_join(cluster: Cluster, observation: ActionObservation, profile: ActionMergeProfile) -> JoinDecision`
- `choose_medoid(cluster: Sequence[ActionObservation], profile: ActionMergeProfile) -> ActionObservation`
- `write_cluster_decision(decision: OccurrenceClusterDecision) -> None`

**Data contract:** Algorithm sorts observations by global start/end/id, evaluates every candidate against all existing members, maintains a real medoid, limits max span/duration, and returns provisional clusters plus `OccurrenceClusterDecision` with pairwise features, hard gates, tie-break, ambiguity and reject reasons. If two clusters are indistinguishable within `ambiguity_margin`, status is `unresolved`; it must not choose randomly.

**Failure/degrade/retry/rollback:** Any stale/invalid member is excluded from fresh aggregation and recorded as a reason; mixed revision/timeline is rejected. No connected-component shortcut is allowed. If an observation can join multiple clusters, choose medoid distance then earliest start then stable cluster ID; near-ties remain unresolved. Aggregation is idempotent on sorted member IDs/profile/version; rerun creates no duplicate occurrence revision.

**Concrete tests:**

- `test_continuous_action_across_two_shards_forms_one_occurrence`。
- `test_continuous_action_across_three_or_more_shards_forms_one_occurrence`。
- `test_two_temporally_separated_actions_remain_two_occurrences`。
- `test_same_action_by_different_subjects_remains_separate`。
- `test_connected_component_bridge_is_split_by_complete_link`。
- `test_ambiguous_cluster_assignment_is_unresolved`。
- `test_overlap_window_duplicates_keep_all_members`。
- `test_aggregation_retry_is_idempotent`。

**Steps:**

- [ ] **Step 1: Build the 18-matrix observation fixtures** needed for cross-shard, repeated action, different subject, hard cut, replay and conflict cases.
- [ ] **Step 2: Write the eight failing aggregation tests** and assert exact cluster/member IDs and reasons.
- [ ] **Step 3: Implement pairwise feature computation, complete-link/medoid join, stable tie-break and decision persistence.**
- [ ] **Step 4: Run** `pytest tests/events/test_occurrence_aggregator.py tests/events/test_bridge_prevention.py -q`; expected: PASS.
- [ ] **Step 5: Commit** `git add src/xihevideo_causal_qa/events/occurrence_aggregator.py src/xihevideo_causal_qa/events/observation.py tests/events/test_occurrence_aggregator.py tests/events/test_bridge_prevention.py && git commit -m "feat: aggregate observations with complete-link occurrence clustering"`。

### Task 3C.6: 实现 EventOccurrence、CanonicalEvent 和 stale revision repository

**Files:**
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\events\canonical_event.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\storage\occurrence_repository.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\migrations\0005_occurrences.sql`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\events\test_occurrence_repository.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\events\test_replay_occurrences.py`

**Interfaces:**
- `publish_occurrence(cluster: ProvisionalCluster, verification: VerificationAggregate, boundary: BoundaryRefinementResult | None) -> EventOccurrenceRevision`
- `link_canonical_event(occurrence_id: str, canonical: CanonicalEvent) -> None`
- `list_fresh_occurrences(video_id: str, revision_id: str, timeline_version: str) -> tuple[EventOccurrence, ...]`
- `mark_occurrence_revision_stale(occurrence_revision_id: str, reason_code: str) -> None`

**Data contract:** `EventOccurrence` stores stable `occurrence_id`, append-only `occurrence_revision_id/revision`, action/subject/object, global range, member observation IDs, supporting/contradicting evidence IDs, verification aggregate, boundary result, precision, replay flag, canonical event link, merge/clustering versions, timeline/checksum, stale status and provenance. `CanonicalEvent` stores normalized event type, event time precision/source and review status; one canonical event may link multiple media occurrences.

**Failure/degrade/retry/rollback:** Only `verification_status=confirmed` may publish a fresh occurrence; unresolved clusters remain provisional. Boundary refinement failure keeps confirmed coarse range and cannot create a precision-dependent causal edge. Fresh listing rejects stale/invalid or mismatched revision/timeline. Replay creates separate occurrence rows even when canonical event is shared; rollback marks new occurrence stale and leaves prior revision active.

**Concrete tests:**

- `test_publish_requires_verification_aggregate`。
- `test_occurrence_member_relation_preserves_all_observations`。
- `test_stale_revision_is_excluded_from_fresh_listing`。
- `test_replay_has_two_media_occurrences_and_one_canonical_event`。
- `test_boundary_failure_keeps_confirmed_coarse_occurrence`。
- `test_revision_mismatch_cannot_publish_occurrence`。

**Steps:**

- [ ] **Step 1: Write migration/repository tests** for append-only occurrence revisions, member relations and canonical links.
- [ ] **Step 2: Run** `pytest tests/events/test_occurrence_repository.py tests/events/test_replay_occurrences.py -q`; expected: FAIL because schema/repository methods are absent.
- [ ] **Step 3: Add tables, unique idempotency keys and repository transaction methods.**
- [ ] **Step 4: Run** the test files plus `pytest tests/events/test_event_evidence.py -q`; expected: PASS with historical stale rows retained.
- [ ] **Step 5: Commit** `git add src/xihevideo_causal_qa/events/canonical_event.py src/xihevideo_causal_qa/storage/occurrence_repository.py src/xihevideo_causal_qa/migrations/0005_occurrences.sql tests/events && git commit -m "feat: persist event occurrences and canonical event lineage"`。

### Task 3C.7: 覆盖主计划 18 项 EventOccurrence 验收矩阵

**Files:**
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\events\occurrence_aggregator.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\events\canonical_event.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\events\test_event_occurrence_matrix.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\events\test_event_absence_semantics.py`

**Interfaces:**
- `run_occurrence_matrix_case(case_id: str, observations: Sequence[ActionObservation], profile: ActionMergeProfile) -> MatrixResult`
- `derive_coverage_aware_status(coverage: Coverage, provider_status: ProviderStatus, candidates: Sequence[EventOccurrence]) -> AnswerEligibility`

**Data contract:** Matrix results include input IDs, mapping digest, cluster decision digest, occurrence revisions, verification status, boundary precision, replay/canonical links, coverage ranges/gaps and prohibited behavior assertions. `event_absent` is legal only when searched coverage is complete, no gap exists, verifier completed normally and the question scope is bounded by that coverage.

**Failure/degrade/retry/rollback:** Any provider error, partial coverage, unresolved identity, stale member or missing verifier yields `unresolved`/`answered_with_limitations`, never event absent. Matrix fixtures are immutable and versioned with the merge profile. A clustering bug fix creates a new result revision and marks the old occurrence stale; it does not rewrite fixture history.

**Concrete tests:**

- `test_matrix_cases_1_to_18_match_expected_occurrence_members_and_spans`。
- `test_event_absent_requires_complete_coverage_and_normal_verifier`。
- `test_partial_provider_failure_returns_unresolved_not_negative`。
- `test_replay_answer_uses_media_occurrences_not_playback_order_for_event_time`。
- `test_all_occurrence_decisions_are_replayable_from_digest`。

**Steps:**

- [ ] **Step 1: Import the 18 cases from main plan §9.1** into immutable JSON fixtures; include cross-shard, repeat, different-subject, overlapping window, stream-copy, checksum/timeline and replay cases.
- [ ] **Step 2: Write failing matrix and absence-semantics tests** with exact expected ranges and forbidden outcomes.
- [ ] **Step 3: Run** `pytest tests/events/test_event_occurrence_matrix.py tests/events/test_event_absence_semantics.py -q`; expected: FAIL until all aggregation/repository rules are wired.
- [ ] **Step 4: Implement matrix runner and coverage-aware status projection without adding answer rendering logic.**
- [ ] **Step 5: Run** `pytest tests/events -q`; expected: PASS and deterministic digest for every case.
- [ ] **Step 6: Commit** `git add src/xihevideo_causal_qa/events tests/events && git commit -m "test: cover occurrence and coverage semantics matrix"`。

---

## 阶段退出门禁（Exit Gate）

Phase 3C 完成必须同时满足：

- [x] 所有 ActionObservation 都绑定 revision/checksum/timeline/mapping/artifact/model provenance，并使用全局半开区间。
- [x] 原始 observation append-only；同 idempotency key 重试不制造重复成员，重叠窗口只折叠成员关系。
- [x] complete-link/medoid、hard-negative gate、最大持续时间、主体/客体/轨迹/lifecycle/hard-cut/replay policy 和 ambiguity margin 全部由版本化 profile 控制。
- [x] 连续动作跨两个、三个或更多 shard 只生成一个 occurrence；时间分离的重复动作和不同主体动作保持多个 occurrence。
- [x] Verifier 只能写事实状态/语义字段；BoundaryRefiner 只能写边界字段；越权输出整批拒绝。
- [x] 验证失败和边界失败语义可解释；confirmed coarse occurrence 不被伪造为 exact，也不建立依赖精度的关键因果边。
- [x] `EventOccurrence` 与 `CanonicalEvent` 分层；replay 在媒体时间上保留多个 occurrence，不能按播放顺序推断 event time。
- [x] provider unavailable、partial、stale、invalid、unresolved 不会被转换成 event absent。
- [x] 主计划 §9.1 的 18 项矩阵、桥接防护、幂等和回放测试全部通过：`pytest tests/events -q`。

Phase 2 只能从本阶段读取 `verification_status=confirmed`、`stale_status=fresh` 的 occurrence 作为 anchor；未经验证的 observation、candidate cluster、motion peak 或 embedding hit 不能成为答案或因果节点。Phase 3D 只能对 fresh evidence/occurrence lineage 生成向量记录。

## 主计划章节对应

| 本实施计划 | 主计划章节 |
|---|---|
| Observation/Evidence contract | §7.7、§7.8、§7.14、§7.15 |
| 去重、merge profile、聚类 | §7.9、§7.10、§7.11、§9.1 |
| EventOccurrence/CanonicalEvent | §7.12、§7.13、§7.16、§7.18 |
| 验证/边界职责 | §5.5、§7.11、§9.2、§12.2 |
| 错误与否定语义 | §10.1、§10.3、§11 |
| 阶段边界 | §8.0 Phase 3、§13 默认决策 |

本文件只规划 Phase 3C 的实现，不修改业务源码，也不改变主计划中 Phase 3A、Phase 3B、Phase 3D、统一 ReAct 或 Agent Runtime 的职责边界。
