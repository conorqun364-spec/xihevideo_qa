# Phase 3A：媒体 Revision、存储与 PTS 时间轴实施计划

> **Standalone implementation override:** 本阶段在 `E:\code\my\_code\xihevideo_causal_qa` 的隔离 worktree 中实施；旧 XiheVideo/XiHeRAG 仓库保持只读。
>
> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 Phase 0 不可变 `OriginalVideoRevision` 身份之上建立 `MediaRevisionRecord`、对象存储引用、`PhysicalSegment` 生命周期和可验证的全局 PTS 映射，为 Phase 3B–3D 提供唯一媒体时间轴。

**Architecture:** `OriginalVideo` 只保存稳定业务身份和 active pointer；Phase 0 `OriginalVideoRevision` 保存 checksum/fingerprint/timeline 身份，Phase 3A `MediaRevisionRecord` 绑定 storage、duration、timebase 和 lifecycle metadata。所有 provider 的局部时间必须经 `OriginalPtsMapping` 转成原视频全局半开区间 `[start_ms, end_ms)`；revision 与派生 artifact 通过 PostgreSQL metadata/CAS 管理，媒体字节只进入对象存储。

**Tech Stack:** Python、FFmpeg/ffprobe、PostgreSQL metadata repository、对象存储（S3/MinIO 兼容接口）、现有 XiheVideo repository/service、pytest。

## Global Constraints

- `OriginalVideoRevision` 是媒体内容和 PTS 的唯一权威；读取必须显式携带 `revision_id`、`source_checksum` 和 `timeline_version`。
- 所有持久化和用户可见时间使用原视频全局半开区间 `[start_ms, end_ms)`；局部时间只能存在于 mapping/provenance。
- PostgreSQL 只保存媒体引用、版本、状态、血缘、CAS 和引用计数；不保存视频/音频 BLOB，也不保存任何实际浮点向量。
- 对象存储保存原视频、物理分片、帧、音频和证据文件；删除必须先通过引用/lease 校验。
- revision 不原地覆盖；active pointer 只能通过带 predecessor 的 CAS 切换。
- checksum、media fingerprint、timebase、PTS mapping 或 storage lease 不一致时失败关闭，不能静默使用旧值。
- 本阶段不实现轻量扫描、智能切分、正式抽帧、EventOccurrence 或 Milvus ANN。
- 本阶段所有新文件只作为后续实施目标；执行本计划时不得修改 Phase 3B–3D 的业务语义。
- Phase 3A must not modify `runtime\errors.py`; required media/mapping/cleanup codes are frozen in Phase 0.
- Artifact DTO/lease/report signatures come from Phase 0 `storage\artifact_contracts.py`; Phase 3A owns their object-store implementation and byte deletion.

---

## 阶段边界与依赖

### 阶段目标

1. 让同一 source checksum 幂等地产生一个不可变 source revision。
2. 让任务策略在创建时冻结，并能计算稳定 `config_hash`、`sampling_profile_hash` 与 `timeline_version`。
3. 对 CFR、VFR、B-frame、负起始 PTS 和 stream-copy 偏移提供单调、可重放的局部到全局映射。
4. 让 `PhysicalSegment` 成为可重建、可清理的派生缓存，而不是新的媒体权威。
5. 在 required stage 未完成、CAS 冲突或映射校验失败时保持旧 active revision 不变。

### 非目标

- 不实现 `LightweightScanner`、`ScanManifest` 或运动峰值检测。
- 不实现 `fps_change`/`curvestream` 抽帧算法。
- 不将 `video_id` 直接升级为媒体版本 ID。
- 不实现跨视频调度、Agent runtime 或统一 ReAct。
- 不在本阶段创建 Milvus collection、写实际向量或发布 `base_index_revision`。

### 前置依赖

- Phase 0 已冻结 `OriginalVideoRevision`、`ProcessingPolicySnapshot`、`ScopeContext`、`GlobalTimeSpan`、artifact port 和错误码。Phase 3A 独占 `MediaRevisionRecord`、`PhysicalSegment`、`OriginalPtsMapping`、`AnalysisWindowMapping` 与 local-time mapping 类型。
- 现有 XiheVideo 的 repository、migration、media fingerprint 和 storage security 模块可被调用，但旧的隐式“按 video_id 取最新媒体”路径必须由本阶段显式封装。
- 测试环境可执行 `ffprobe`；无媒体二进制时使用固定 JSON fixture 驱动纯映射测试，不能跳过契约测试。

### Migration ownership

- Phase 3A 独占 `src\xihevideo_causal_qa\migrations\0002_media_timeline.sql`。
- 本阶段不得修改 `services\migrations.py` 或 `0001_contract_baseline.sql`。
- 媒体持久化集中在 `storage\media_repository.py`，不与 Phase 4A 的 runtime repository 共写文件。

## 文件责任地图

| 责任 | Create | Modify | Test |
|---|---|---|---|
| 时间轴契约和映射 | `src\xihevideo_causal_qa\media\timeline.py`、`pts_mapping.py`、`ffprobe_timestamps.py`、`services\media_fingerprint.py` | 无 | `tests\media\test_timeline_contracts.py`、`test_pts_mapping.py`、`test_ffprobe_timestamps.py` |
| revision/CAS | `src\xihevideo_causal_qa\services\revision_service.py`、`storage\media_repository.py`、`migrations\0002_media_timeline.sql` | 无 | `tests\media\test_revision_service.py`、`tests\storage\test_revision_cas.py`、`test_media_migration.py` |
| artifact 生命周期 | `src\xihevideo_causal_qa\storage\artifact_gc.py`、`storage\object_store.py` | `storage\media_repository.py` | `tests\storage\test_artifact_gc.py` |
| schema fixture | `tests\fixtures\media\cfr.json`、`vfr.json`、`stream_copy_offset.json`、`negative_pts.json` | — | `tests\media\test_integration_revision_timeline.py` |

每个 Create/Modify 文件必须只承担表中职责。若现有模块已经提供同名能力，实施者应在原文件内加入显式 revision-aware API，而不是再建立第二套隐式缓存。

---

### Task 3A.1: 冻结媒体契约与 ProcessingPolicySnapshot

**Files:**
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\media\timeline.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\media\__init__.py`
- Consumes: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\services\revision_contracts.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\media\test_timeline_contracts.py`

**Interfaces:**
- `MediaRevisionRecord.bind(revision: OriginalVideoRevision, storage_key: str, duration_ms: int, source_timebase: str, created_at: datetime) -> MediaRevisionRecord`
- `ProcessingPolicySnapshot.freeze(raw_policy: Mapping[str, Any]) -> ProcessingPolicySnapshot`
- `ProcessingPolicySnapshot.digest() -> str`
- `LocalTimeSpan(start_ms: int, end_ms: int, time_basis: TimeBasis)` accepts only physical-segment or analysis-window local basis and rejects empty ranges.
- `TimelineContext.require(revision_id: str, source_checksum: str, timeline_version: str) -> None` raises `RevisionMismatchError` on any mismatch.

**Data contract:**

```text
MediaRevisionRecord:
  revision: Phase0 OriginalVideoRevision
  storage_key: str
  duration_ms: int
  source_timebase: str
  created_at: datetime

MediaRevisionStatus (repository metadata only): staged|active|stale|invalid

ProcessingPolicySnapshot:
  policy_snapshot_id: str
  frame_sampling_method: fps_change|curvestream
  scan_resolution / scan_step_ms
  motion_peak_method / motion_peak_algorithm_version
  motion_peak_percentile / motion_peak_z_threshold
  motion_peak_min_distance_seconds / motion_peak_merge_window_seconds
  smart_segment_min/max_seconds
  sampling_profile_hash / strategy_version
  config_hash: str
```

**Failure/degrade/retry/rollback:** 非法枚举、负 duration、空 checksum、空 timebase 或缺少版本字段直接 `contract_invalid`；不能默认采用 `curvestream` 或当前系统配置。相同 canonical payload 重试必须返回相同 digest；策略变化只能生成新 snapshot，不能修改旧 snapshot。回滚只允许让 active pointer 回到上一已验证 snapshot，不删除历史 snapshot。

**Concrete tests:**

- `test_policy_snapshot_rejects_xiherag_auto_and_hybrid`：传入 `auto`/`hybrid`，期望 `contract_invalid`。
- `test_policy_snapshot_digest_is_stable_after_key_reordering`：同一字段不同输入顺序得到同一 `config_hash`。
- `test_local_time_span_is_half_open_non_empty_and_not_global`：`[100,100)`、负起点和 original-global basis 均拒绝。
- `test_timeline_context_rejects_mismatched_revision_or_timeline`：三种 mismatch 均产生稳定错误码。

**Steps:**

- [ ] **Step 1: Write the failing tests** named above and assert exact exception/error code, not just a truthy result.
- [ ] **Step 2: Run** `pytest tests/media/test_timeline_contracts.py -q`; expected: FAIL because contracts are absent.
- [ ] **Step 3: Import Phase 0 revision/policy types and add only MediaRevisionRecord, repository lifecycle enum, local-time/mapping dataclasses and canonical digest validation.**
- [ ] **Step 4: Run** `pytest tests/media/test_timeline_contracts.py -q`; expected: PASS with four tests.
- [ ] **Step 5: Commit** `git add src/xihevideo_causal_qa/media tests/media/test_timeline_contracts.py && git commit -m "feat: freeze media revision and timeline contracts"`.

### Task 3A.2: 实现 ffprobe 元数据、checksum 与 media fingerprint

**Files:**
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\media\ffprobe_timestamps.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\services\media_fingerprint.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\media\test_ffprobe_timestamps.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\fixtures\media\cfr.json`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\fixtures\media\vfr.json`

**Interfaces:**
- `probe_media(path: str, runner: FfprobeRunner) -> MediaProbe`
- `iter_packet_timestamps(path: str, stream_selector: str, runner: FfprobeRunner) -> Iterator[RawTimestamp]`
- `compute_source_checksum(path: str, chunk_size: int = 1 << 20) -> str`
- `compute_media_fingerprint(probe: MediaProbe, source_checksum: str) -> str`

**Data contract:** `MediaProbe` must retain duration, stream index/type, codec, `time_base`, start PTS, frame/packet count when available, width/height, audio sample rate and ffprobe version. Missing optional count is represented as `None`, never as zero. Fingerprint input is canonicalized probe metadata plus checksum; changing stream order, codec, duration or checksum changes the fingerprint.

**Failure/degrade/retry/rollback:** ffprobe non-zero exit, malformed JSON, missing primary video stream or non-positive duration returns `probe_failed`/`media_invalid`; no revision is created. Packet timestamp gaps are preserved for the mapper rather than interpolated here. A transient subprocess timeout may retry once with the same command and idempotency key; a second failure leaves the job `revision_failed_retryable`.

**Concrete tests:**

- `test_probe_preserves_vfr_packet_pts_without_interpolation`。
- `test_probe_rejects_missing_video_stream`。
- `test_fingerprint_changes_when_source_checksum_changes`。
- `test_probe_timeout_is_retryable_but_malformed_json_is_not`。

**Steps:**

- [ ] **Step 1: Add fixtures** containing a 90 kHz CFR stream, a VFR stream with non-uniform packet PTS, and a missing-video-stream response.
- [ ] **Step 2: Write the four failing tests** using a fake runner that records command arguments.
- [ ] **Step 3: Implement strict JSON parsing, checksum streaming, and canonical fingerprinting; preserve raw PTS/timebase.**
- [ ] **Step 4: Run** `pytest tests/media/test_ffprobe_timestamps.py -q`; expected: PASS and exactly one ffprobe invocation per successful probe.
- [ ] **Step 5: Commit** `git add src/xihevideo_causal_qa/media/ffprobe_timestamps.py src/xihevideo_causal_qa/services/media_fingerprint.py tests/media/test_ffprobe_timestamps.py tests/fixtures/media && git commit -m "feat: add revision media probe and fingerprint"`.

### Task 3A.3: 实现 OriginalVideoRevision repository 与 CAS 发布

**Files:**
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\services\revision_service.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\storage\media_repository.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\migrations\0002_media_timeline.sql`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\media\test_revision_service.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\storage\test_revision_cas.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\storage\test_media_migration.py`

**Interfaces:**
- `create_or_get_source_revision(key: MediaRevisionKey, source_path: str, storage_key: str) -> MediaRevisionRecord`
- `get_revision(scope: ScopeContext) -> MediaRevisionRecord`
- `publish_revision(revision_id: str, expected_active_revision_id: str | None, readiness: RevisionReadiness) -> PublishResult`
- `mark_revision_stale(revision_id: str, reason_code: str) -> None`

**Data contract:** `MediaRevisionKey` contains `tenant_id/organization_id/video_id/source_checksum`. Add `original_video_revisions` with unique `(tenant_id, organization_id, video_id, source_checksum)`, immutable Phase 0 revision fields, separate lifecycle `status`, `created_at`, and an active-pointer record keyed by tenant/organization/video and carrying `expected_previous_revision_id`. `publish_revision` is the only write path for active pointers; it returns `cas_conflict` without changing either pointer when predecessor mismatches.

**Failure/degrade/retry/rollback:** Duplicate source checksum returns the existing immutable row after revalidating storage checksum. Concurrent publish uses transaction/CAS and one winner; loser reloads current active pointer and reports `cas_conflict`. Required stage incomplete returns `revision_not_ready`; no partial active pointer. Rollback points to the previous active revision and marks the failed candidate `stale`, preserving all lineage.

**Concrete tests:**

- `test_same_checksum_is_idempotent_and_does_not_duplicate_revision`。
- `test_changed_content_creates_new_revision_without_overwriting_old_row`。
- `test_publish_requires_all_required_stages`。
- `test_publish_cas_conflict_preserves_previous_active_pointer`。
- `test_revision_read_requires_explicit_checksum_and_timeline`。

**Steps:**

- [ ] **Step 1: Write migration and repository contract tests** with a temporary PostgreSQL-compatible test database or the project’s repository test adapter; assert unique keys and transaction boundaries.
- [ ] **Step 2: Run** `pytest tests/media/test_revision_service.py tests/storage/test_revision_cas.py -q`; expected: FAIL because tables/API are absent.
- [ ] **Step 3: Add migrations and implement transactional create/get/publish methods.** The read method must require all three identity fields.
- [ ] **Step 4: Run the same tests plus** `pytest tests/indexing/test_migrations.py -q`; expected: PASS and both `0001` and `0002` remain repeatable and checksum-protected.
- [ ] **Step 5: Commit** `git add src/xihevideo_causal_qa/services/revision_service.py src/xihevideo_causal_qa/storage/media_repository.py src/xihevideo_causal_qa/migrations/0002_media_timeline.sql tests/media/test_revision_service.py tests/storage/test_revision_cas.py tests/storage/test_media_migration.py && git commit -m "feat: add immutable media revision CAS"`.

### Task 3A.4: 实现 local→global PTS mapping

**Files:**
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\media\pts_mapping.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\media\timeline.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\media\test_pts_mapping.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\fixtures\media\stream_copy_offset.json`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\fixtures\media\negative_pts.json`

**Interfaces:**
- `build_pts_mapping(raw_timestamps: Sequence[RawTimestamp], revision: OriginalVideoRevision) -> OriginalPtsMapping`
- `map_local_range(mapping: OriginalPtsMapping, local_start_ms: int, local_end_ms: int) -> MappedRange`
- `validate_mapping(mapping: OriginalPtsMapping, max_error_ms: int) -> MappingValidation`
- `map_physical_segment(segment: PhysicalSegment, mapping: OriginalPtsMapping) -> AnalysisWindowMapping`

**Data contract:** Every mapping row retains `local_pts`, `local_timebase`, `original_pts`, `source_timebase`, `local_ms`, `global_ms`, `requested_start_ms`, `actual_first_decode_pts_ms`, `mapping_error_ms`, `timestamp_mapping_version`, and `mapping_status`. Mapping is monotonic and half-open; actual first decoded PTS, not requested cut point, determines `timeline_origin_ms`.

**Failure/degrade/retry/rollback:** Non-monotonic PTS, mixed source checksum, missing timebase, mapping error above the frozen threshold, or extrapolation outside validated coverage yields `mapping_invalid` and blocks observation publication. A pure CFR mapping may use a validated rational timebase; VFR/B-frame/stream-copy must use actual timestamp interpolation/lookup. No fallback to average FPS or `requested_start_ms + local_ms` is allowed. Rebuilding a mapping creates a new `timestamp_mapping_version` and invalidates dependent local observations.

**Concrete tests:**

- `test_cfr_mapping_is_monotonic_and_half_open`。
- `test_vfr_mapping_uses_packet_pts_not_average_fps`。
- `test_stream_copy_uses_actual_first_pts_and_preserves_480ms_offset`。
- `test_negative_start_pts_are_normalized_with_explicit_origin`。
- `test_non_monotonic_mapping_is_invalid_and_blocks_publish`。
- `test_mapping_error_over_threshold_marks_stale_dependency`。

**Steps:**

- [ ] **Step 1: Write fixture-driven tests** for CFR, VFR, B-frame reorder, negative PTS and a stream-copy request at 180000 ms with actual first PTS 179520 ms.
- [ ] **Step 2: Run** `pytest tests/media/test_pts_mapping.py -q`; expected: FAIL with missing mapper.
- [ ] **Step 3: Implement rational timebase conversion, monotonic validation, actual-origin calculation, and explicit mapping status.**
- [ ] **Step 4: Run** `pytest tests/media/test_pts_mapping.py -q`; expected: PASS; the stream-copy expected global range must use 179520 ms origin rather than requested 180000 ms.
- [ ] **Step 5: Commit** `git add src/xihevideo_causal_qa/media/timeline.py src/xihevideo_causal_qa/media/pts_mapping.py tests/media/test_pts_mapping.py tests/fixtures/media && git commit -m "feat: map local media time to validated global PTS"`.

### Task 3A.5: 实现 PhysicalSegment、对象存储引用和 artifact GC

**Files:**
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\storage\artifact_gc.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\storage\object_store.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\storage\media_repository.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\storage\test_artifact_gc.py`

**Interfaces:**
- `get_or_create_physical_segment(key: PhysicalSegmentKey, producer: Callable[[], ProducedArtifact]) -> PhysicalSegment`
- `acquire_artifact_lease(lease: ArtifactLease) -> ArtifactLease`
- `release_artifact_lease(lease: ArtifactLease) -> ArtifactLease`
- `collect_expired_artifacts(now: datetime) -> CleanupReport`

**Data contract:** `PhysicalSegment` stores a Phase 0 `ArtifactRef`, requested and actual ranges, `timeline_origin_ms`, `source_timebase`, `timestamp_mapping_version`, `content_hash`, `ref_count`, `expires_at`, `cache_status`, and provenance. Suggested keys are `derived/{tenant_id}/{organization_id}/{video_id}/{source_checksum}/{plan_version}/{physical_segment_id}`. Artifact deletion never removes `ActionObservation`, `EventOccurrence`, runtime ledger, or lineage rows. `ArtifactLease` and `CleanupReport` are imported unchanged from `storage\artifact_contracts.py`.

**Failure/degrade/retry/rollback:** Cache hit must revalidate source checksum, policy hash, mapping version and content hash. Producer failure leaves `failed_retryable` metadata without a dangling “ready” reference. Cleanup skips active leases, audit freezes, answer references and nonzero refcount. Object delete failure marks `cleanup_failed` and is retryable; metadata is not deleted before object deletion is acknowledged. Rollback is metadata-only: a failed artifact can be marked stale and regenerated from the immutable source.

**Concrete tests:**

- `test_cache_hit_rejects_wrong_policy_or_timeline`。
- `test_lease_prevents_cleanup_until_release`。
- `test_answer_trace_reference_blocks_ttl_cleanup`。
- `test_object_delete_failure_keeps_lineage_and_marks_retryable`。
- `test_rebuild_uses_revision_checksum_in_storage_key`。

**Steps:**

- [ ] **Step 1: Write tests** with a fake object store that can fail delete and a fake clock for TTL boundaries.
- [ ] **Step 2: Run** `pytest tests/storage/test_artifact_gc.py -q`; expected: FAIL because lease/GC API is absent.
- [ ] **Step 3: Implement idempotent artifact registration, lease CAS, reference checks and retryable cleanup.**
- [ ] **Step 4: Run** `pytest tests/storage/test_artifact_gc.py tests/storage/test_revision_cas.py -q`; expected: PASS and immutable media lineage remains after cleanup.
- [ ] **Step 5: Commit** `git add src/xihevideo_causal_qa/storage tests/storage/test_artifact_gc.py && git commit -m "feat: manage physical segment artifacts with leases"`.

### Task 3A.6: 集成 revision、PTS 和 readiness gate

**Files:**
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\media\readiness.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\services\revision_service.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\storage\media_repository.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\media\test_integration_revision_timeline.py`

**Interfaces:**
- `validate_media_revision(revision_id: str) -> MediaReadiness`
- `commit_mapping(revision_id: str, mapping: OriginalPtsMapping) -> None`
- `publish_if_ready(revision_id: str, expected_active_revision_id: str | None) -> PublishResult`

**Data contract:** `MediaReadiness` exposes `revision_id`, `checksum_ok`, `timeline_ok`, `mapping_coverage`, `artifact_integrity`, `required_stage_status`, and `publishable`. `publishable` is true only when all required checks are complete; partial coverage remains explicit and cannot be interpreted as exhaustive.

**Failure/degrade/retry/rollback:** Any required stage in `pending|failed|invalid|stale` blocks publish. A transient validation failure returns `failed_retryable` without changing active revision. A CAS failure leaves the current active revision untouched. Rollback selects the previous active revision and emits a trace event naming the failed candidate and reason.

**Concrete tests:**

- `test_integration_requires_checksum_timeline_and_mapping_coverage`。
- `test_partial_mapping_cannot_publish_active_revision`。
- `test_publish_failure_keeps_previous_revision_queryable`。
- `test_new_revision_does_not_mutate_old_mapping_or_artifact_references`。

**Steps:**

- [ ] **Step 1: Write integration tests** that create two source revisions, invalidate the second mapping, attempt publish, then verify reads still resolve to the first active revision.
- [ ] **Step 2: Run** `pytest tests/media/test_integration_revision_timeline.py -q`; expected: FAIL before readiness service exists.
- [ ] **Step 3: Implement readiness aggregation and transactionally connect it to revision CAS.**
- [ ] **Step 4: Run** `pytest tests/media tests/storage -q`; expected: PASS with no active pointer change on any failed gate.
- [ ] **Step 5: Commit** `git add src/xihevideo_causal_qa/media/readiness.py src/xihevideo_causal_qa/services/revision_service.py src/xihevideo_causal_qa/storage/media_repository.py tests/media/test_integration_revision_timeline.py && git commit -m "feat: gate media revision publication on timeline integrity"`.

---

## 阶段退出门禁（Exit Gate）

Phase 3A 完成必须同时满足：

- [ ] 同一 `(video_id, source_checksum)` 只生成一个不可变 revision；媒体变化不会覆盖旧 revision。
- [ ] active pointer 只通过 CAS 切换；required stage 未完成或 CAS 冲突时旧 active revision 保持可读。
- [ ] CFR、VFR、B-frame、负起始 PTS 和 stream-copy 偏移均能生成单调、可重放的全局映射。
- [ ] requested start 与 actual first PTS 不一致时，映射使用 actual PTS；禁止平均 FPS 和请求切点替代实际时间。
- [ ] mapping error、checksum、timeline 或 timebase 不一致的输入不会进入后续 observation。
- [ ] PhysicalSegment cache 命中校验 revision、checksum、policy hash、mapping version；GC 不删除仍被答案/审计/lease 引用的 artifact。
- [ ] PostgreSQL 无视频 BLOB、音频 BLOB 或实际浮点向量；对象存储引用可重建。
- [ ] `pytest tests/media tests/storage -q` 全部通过，且 migration 在干净数据库与重复执行下均幂等。
- [ ] Git diff 只新增 `0002_media_timeline.sql`，未改动 `0001` 和 migration runner。
- [ ] Git diff 未修改 `runtime/errors.py` 或 `storage/artifact_contracts.py`；对象删除和 GC 只有 Phase 3A 实现。

Phase 3B 必须把本阶段的 `OriginalVideoRevision`、`TimelineContext` 和 `AnalysisWindowMapping` 作为唯一输入；不得直接读取 provider 的局部时间或按 `video_id` 取最新媒体。Phase 3C/3D 只有在本阶段的 mapping/readiness gate 通过后才能写入观察、向量或索引清单。

## 主计划章节对应

| 本实施计划 | 主计划章节 |
|---|---|
| 契约、revision、policy snapshot | §3.1、§7.1、§7.3、§7.4、§7.15 |
| ffprobe、PTS、stream-copy/VFR | §3.4、§3.4.2、§7.7、§9.1、§9.4 |
| PhysicalSegment、对象存储、GC | §3.4.1、§7.16、§10.1、§11 |
| readiness/CAS/回滚 | §3.7、§7.3、§7.14、§11、§12.2 |
| 阶段边界 | §8.0 Phase 3、§13 默认决策 |

本文件只规划 Phase 3A 的实现，不修改业务源码，也不改变主计划中 Phase 3B–3D、因果 ReAct 或 Agent Runtime 的职责边界。
