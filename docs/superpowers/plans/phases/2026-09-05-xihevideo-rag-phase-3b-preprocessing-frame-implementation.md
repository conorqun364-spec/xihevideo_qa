# Phase 3B：轻量扫描、智能切分与动态抽帧实施计划

> **Standalone implementation override:** 本阶段在 `E:\code\my\_code\xihevideo_causal_qa` 内实施；旧 XiheVideo/XiHeRAG 仓库保持只读。
>
> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 完成“切分前一次轻量扫描 → 智能切分 → 切分后正式抽帧”的可复用单视频处理链，并让 `fps_change` 与 `curvestream` 成为真实、可审计、可动态配置的生产策略。

**Architecture:** `LightweightScanner` 只对一个 `OriginalVideoRevision` 执行一次低分辨率扫描并发布 `ScanManifest`。`SmartSegmentPlanner` 只消费该 manifest 生成连续的 `SegmentPlan`、`ProcessingShard` 和可扩展的 `AnalysisWindow`；ProcessingShard 只承担并发、重试和 checkpoint。正式抽帧通过统一 `FrameStrategy.extract(segment, snapshot, scan_manifest)` 协议运行，不能再次扫描全视频，也不能把项目名 `xiherag` 当作算法名。

**Tech Stack:** Python、FFmpeg/ffprobe、OpenCV/光流或灰度差、CurveStream、PostgreSQL metadata、对象存储 artifact、pytest。

## Global Constraints

- 每个媒体 revision 只执行一次逻辑轻扫；manifest 按 `(original_video_revision_id, scan_version, config_hash)` 幂等。
- 运动峰值使用视频自身有效样本的 P95 或 `robust_z_score >= 3.0`；默认最小距离 2 秒、合并窗口 1 秒。
- 轻扫不得读取或复用正式抽帧的 `change_threshold`、`scene_threshold` 或 `change_supplement_limit`。
- 正式抽帧生产枚举只有 `fps_change|curvestream`；`xiherag`、`auto`、`hybrid` 由 schema 拒绝，旧值只能经显式迁移并留下 trace。
- `ProcessingShard` 必须连续、无重叠、无缺口；`AnalysisWindow` 可以重叠且可跨 shard 扩窗。
- 峰值是切分/资源分配信号，不是动作事实、`EventOccurrence` 或因果结论。
- 未完成 scan/segment/frame required stage 时不能发布 `basic_ready`；partial coverage 必须保留 gap 和稳定原因码。
- 本阶段不生成 confirmed `EventOccurrence`、不实现统一 ReAct、不写生产实际向量。

---

## 阶段边界与依赖

### 阶段目标

1. 生成可校验、可重放的 `ScanManifest`，包含场景、静音、黑场、运动分数分布、峰值组和 coverage/gap。
2. 用一次扫描结果生成满足最小/最大时长的 `SegmentPlan`，并稳定地产生 shard/window/checkpoint。
3. 把 `fps_change` 与 `curvestream` 真实接入 registry；请求策略、有效策略、fallback 原因均可追踪。
4. 使正式抽帧只读取当前 segment、冻结策略快照和对应 scan manifest。
5. 支持长视频单视频 checkpoint 恢复，错误隔离，不提前发布 readiness。

### 非目标

- 不重新实现 Phase 3A 的 source revision、ffprobe PTS 或对象存储权威。
- 不把运动峰值直接转换为事件或确认结果。
- 不实现跨视频租户公平调度；只提供可供 Phase 4B 使用的单视频 stage lease/checkpoint。
- 不执行多模态模型推理、EmbeddingRecord、Milvus 或 Query+Seed 检索。
- 不修改 XiheVideo `AgentService + QueryEngine` 的主 Agent 形态。

### 前置依赖

- Phase 3A 已发布 `OriginalVideoRevision`、`TimelineContext`、`ProcessingPolicySnapshot`、`PhysicalSegment` 和 PTS mapping API。
- Phase 0 已冻结 `ScanManifest`、`SegmentPlan`、`ProcessingShard`、`AnalysisWindow`、`FrameSelection` 字段。
- 现有 `src/xihevideo_causal_qa/providers/curvestream_sampler.py`、`src/xihevideo_causal_qa/providers/video_providers.py` 和长视频分析入口可作为适配对象，但不应把现有 provider 行为直接视为新契约。

### Migration ownership

- Phase 3B 独占 `src\xihevideo_causal_qa\migrations\0004_preprocessing.sql`。
- 预处理持久化集中在 `storage\preprocessing_repository.py`；不得修改 Phase 3A media repository、Phase 4A runtime repository 或稳定 migration runner。

### Implementation status（2026-09-15）

本计划的 Task 3B.1–3B.6 已实现并通过阶段测试。已交付一次扫描复用、P95/MAD/robust-z 峰值、连续 shard/window、`fps_change` 与 `curvestream` 策略 registry、checkpoint/resume/readiness，以及 `0004_preprocessing.sql`。运动峰值仍只作为切分和资源信号，不直接发布事件事实。

## 文件责任地图

| 责任 | Create | Modify | Test |
|---|---|---|---|
| 扫描契约和实现 | `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\preprocessing\contracts.py`、`scanner.py`、`motion_peaks.py` | `src\xihevideo_causal_qa\storage\preprocessing_repository.py`、`migrations\0004_preprocessing.sql` | `tests\preprocessing\test_scan_manifest.py`、`test_motion_peaks.py` |
| 智能切分 | `src\xihevideo_causal_qa\preprocessing\segment_planner.py`、`shard_planner.py` | `src\xihevideo_causal_qa\services\video_analysis_service.py` | `tests\preprocessing\test_segment_planner.py`、`test_shard_windows.py` |
| 抽帧 registry/策略 | `src\xihevideo_causal_qa\frames\contracts.py`、`strategy_registry.py`、`fps_change_strategy.py`、`curvestream_strategy.py` | `src\xihevideo_causal_qa\providers\video_providers.py`、`src\xihevideo_causal_qa\config.py` | `tests\frames\test_strategy_registry.py`、`test_fps_change_strategy.py`、`test_curvestream_strategy.py` |
| checkpoint/readiness | `src\xihevideo_causal_qa\preprocessing\pipeline.py` | `src\xihevideo_causal_qa\storage\preprocessing_repository.py` | `tests\preprocessing\test_preprocessing_pipeline.py`、`test_long_video_checkpoint.py` |

---

### Task 3B.1: 定义 ScanManifest、峰值和 SegmentPlan 契约

**Files:**
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\preprocessing\contracts.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\preprocessing\__init__.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\services\schema.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\preprocessing\test_scan_manifest.py`

**Interfaces:**
- `ScanManifest.validate_for(revision: OriginalVideoRevision, policy: ProcessingPolicySnapshot) -> None`
- `ScanManifest.digest() -> str`
- `SegmentPlan.validate_coverage(duration_ms: int) -> CoverageValidation`
- `AnalysisWindow.from_shard(shard: ProcessingShard, context_before_ms: int, context_after_ms: int, duration_ms: int) -> AnalysisWindow`

**Data contract:**

```text
ScanManifest:
  scan_manifest_id / original_video_revision_id
  source_checksum / timeline_version
  scan_resolution / scan_step_ms
  motion_peak_method / algorithm_version / normalization_version
  motion_peak_percentile / motion_peak_z_threshold
  motion_peak_min_distance_seconds / motion_peak_merge_window_seconds
  motion_score_median / motion_score_mad / motion_score_p95 / sample_count
  motion_peak_groups[]
  scene_ranges / silence_ranges / black_ranges
  coverage_ranges / gap_ranges
  status: succeeded|partial|failed
  fallback_reason / degraded_reason / config_hash / provenance

SegmentPlan:
  segment_plan_id / revision_id / scan_manifest_id / plan_version
  segments[] / boundary_decisions[] / motion_peak_refs[]

ProcessingShard:
  processing_shard_id / segment_id / ordinal / start_ms / end_ms
  status / checkpoint_ref / idempotency_key

AnalysisWindow:
  analysis_window_id / shard_id / start_ms / end_ms
  context_before_ms / context_after_ms / mapping_status
```

**Failure/degrade/retry/rollback:** 缺少 checksum/timeline/revision 或 scan config mismatch 时 `manifest_incompatible`；负范围、重叠 shard 或 coverage gap 在 planner 输出阶段拒绝。Schema 不允许把 `motion_score` 与正式帧分数混用。旧 manifest 不修改；新参数创建新 manifest/version，失败时继续使用上一已验证 manifest，但必须显式报告 fallback。

**Concrete tests:**

- `test_scan_manifest_rejects_wrong_revision_checksum`。
- `test_segment_plan_rejects_overlap_and_gap`。
- `test_analysis_window_is_clamped_to_original_duration`。
- `test_scan_and_frame_motion_namespaces_are_distinct`。

**Steps:**

- [ ] **Step 1: Write the four failing contract tests** and assert exact status/reason codes.
- [ ] **Step 2: Run** `pytest tests/preprocessing/test_scan_manifest.py -q`; expected: FAIL because contracts are absent.
- [ ] **Step 3: Implement immutable contracts, canonical digest, coverage validation and window clamping.**
- [ ] **Step 4: Run** `pytest tests/preprocessing/test_scan_manifest.py -q`; expected: PASS.
- [ ] **Step 5: Commit** `git add src/xihevideo_causal_qa/preprocessing src/xihevideo_causal_qa/services/schema.py tests/preprocessing/test_scan_manifest.py && git commit -m "feat: define preprocessing manifest and segment contracts"`.

### Task 3B.2: 实现一次轻量扫描与自适应运动峰值

**Files:**
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\preprocessing\scanner.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\preprocessing\motion_peaks.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\storage\preprocessing_repository.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\migrations\0004_preprocessing.sql`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\preprocessing\test_motion_peaks.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\preprocessing\test_scan_reuse.py`

**Interfaces:**
- `scan_revision(revision: OriginalVideoRevision, policy: ProcessingPolicySnapshot, decoder: ScanDecoder) -> ScanManifest`
- `motion_score_from_pair(previous: ScanFrame, current: ScanFrame, method: MotionPeakMethod, normalization_version: str) -> float`
- `detect_motion_peak_groups(samples: Sequence[MotionSample], policy: MotionPeakPolicy) -> tuple[MotionPeakGroup, ...]`
- `load_or_run_scan(revision_id: str, scan_version: str, config_hash: str) -> ScanManifest`

**Data contract:** `optical_flow_mean` uses normalized mean flow magnitude; `normalized_gray_diff` uses `mean(abs(gray_t-gray_t-1))/255.0`. Candidate points must first be local maxima. Threshold is `score >= P95 OR robust_z >= 3.0`; `MAD=0` or insufficient sample count uses percentile only and records `degraded_reason`. Candidates are merged within 1 second, then NMS enforces 2 seconds; ties keep the higher score, then earlier timestamp. Every group stores members, range, representative, score, percentile, z-score and merge/suppress reason.

**Failure/degrade/retry/rollback:** Decoder timeout or corrupt frame creates `partial` manifest with exact `gap_ranges`; it cannot become exhaustive negative. If samples are below the algorithm-versioned minimum, write `insufficient_scan_samples` and empty/partial peaks rather than fabricate values. `change_threshold` is not read by scanner. A retry uses the same revision/policy/config idempotency key; a changed policy creates a new manifest. If scene/silence/black detection fails, preserve successful motion coverage and a separate detector failure code.

**Concrete tests:**

- `test_static_video_has_no_fake_peak_and_complete_coverage`。
- `test_bursty_motion_uses_video_local_p95`。
- `test_mad_zero_uses_percentile_and_records_degraded_reason`。
- `test_candidates_within_one_second_merge_to_one_group`。
- `test_groups_obey_two_second_nms_with_deterministic_tie_break`。
- `test_insufficient_samples_is_partial_not_event_absent`。
- `test_change_threshold_does_not_change_scan_peak_digest`。
- `test_same_revision_scan_is_reused_without_second_decoder_pass`。

**Steps:**

- [ ] **Step 1: Create deterministic synthetic frame-pair fixtures** for static, constant-speed, burst, compression-noise and brightness-shift videos.
- [ ] **Step 2: Write the eight failing tests** with a decoder spy counting full-video passes.
- [ ] **Step 3: Implement motion score normalization, local maxima, percentile/MAD statistics, merge/NMS and manifest persistence.**
- [ ] **Step 4: Run** `pytest tests/preprocessing/test_motion_peaks.py tests/preprocessing/test_scan_reuse.py -q`; expected: PASS and one logical scan per revision/config.
- [ ] **Step 5: Commit** `git add src/xihevideo_causal_qa/preprocessing/scanner.py src/xihevideo_causal_qa/preprocessing/motion_peaks.py src/xihevideo_causal_qa/storage/preprocessing_repository.py src/xihevideo_causal_qa/migrations/0004_preprocessing.sql tests/preprocessing/test_motion_peaks.py tests/preprocessing/test_scan_reuse.py && git commit -m "feat: add one-pass adaptive lightweight scan"`.

### Task 3B.3: 实现 SmartSegmentPlanner、ProcessingShard 和 AnalysisWindow

**Files:**
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\preprocessing\segment_planner.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\preprocessing\shard_planner.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\services\video_analysis_service.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\preprocessing\test_segment_planner.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\preprocessing\test_shard_windows.py`

**Interfaces:**
- `plan_segments(manifest: ScanManifest, policy: ProcessingPolicySnapshot, duration_ms: int) -> SegmentPlan`
- `materialize_shards(plan: SegmentPlan, shard_duration_ms: int) -> tuple[ProcessingShard, ...]`
- `build_analysis_windows(shards: Sequence[ProcessingShard], context_before_ms: int, context_after_ms: int, duration_ms: int) -> tuple[AnalysisWindow, ...]`
- `record_boundary_decision(manifest_peak_id: str, decision: adopted|merged|ignored, reason: str) -> BoundaryDecision`

**Data contract:** Planner combines scene, silence, black ranges, motion peak groups and min/max duration. Peaks are weighted boundary candidates only; each peak gets `adopted|merged|ignored` and a reason. Shards are continuous `[start,end)` with ordinal order; windows may overlap and must retain the shard range plus context values. Segment/shard/window IDs include revision and plan version, never only timestamp.

**Failure/degrade/retry/rollback:** Partial scan cannot produce an exhaustive “no boundary” plan; uncovered gaps become explicit `coverage_gap` and block readiness. If constraints cannot produce valid min/max ranges, return `segmentation_failed` with diagnostic boundary decisions rather than silently using fixed windows. Planner retry is deterministic for the same manifest/policy; a new policy creates a new plan version. Old plans remain readable and are never overwritten.

**Concrete tests:**

- `test_planner_consumes_peaks_without_using_peak_as_event_boundary`。
- `test_planner_satisfies_min_max_duration_and_full_coverage`。
- `test_processing_shards_are_contiguous_non_overlapping_and_ordered`。
- `test_analysis_windows_cross_shard_boundary_with_clamped_context`。
- `test_partial_scan_gap_blocks_exhaustive_plan_readiness`。
- `test_plan_replay_has_same_boundaries_and_decision_reasons`。

**Steps:**

- [ ] **Step 1: Write fixture-based planner tests** for scene cuts, silence, black frames, burst peaks and no peaks.
- [ ] **Step 2: Run** `pytest tests/preprocessing/test_segment_planner.py tests/preprocessing/test_shard_windows.py -q`; expected: FAIL because planner modules are absent.
- [ ] **Step 3: Implement weighted boundary selection, min/max repair, contiguous shard materialization and cross-boundary windows.**
- [ ] **Step 4: Run** the same tests; expected: PASS with stable plan digest.
- [ ] **Step 5: Commit** `git add src/xihevideo_causal_qa/preprocessing/segment_planner.py src/xihevideo_causal_qa/preprocessing/shard_planner.py src/xihevideo_causal_qa/services/video_analysis_service.py tests/preprocessing/test_segment_planner.py tests/preprocessing/test_shard_windows.py && git commit -m "feat: plan smart segments and cross-shard analysis windows"`.

### Task 3B.4: 建立 FrameStrategyRegistry 与 fps_change 策略

**Files:**
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\frames\contracts.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\frames\strategy_registry.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\frames\fps_change_strategy.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\frames\__init__.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\config.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\frames\test_strategy_registry.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\frames\test_fps_change_strategy.py`

**Interfaces:**
- `FrameStrategy.extract(segment: AnalysisWindow, snapshot: ProcessingPolicySnapshot, scan_manifest: ScanManifest) -> FrameSelectionBatch`
- `FrameStrategyRegistry.resolve(name: str) -> FrameStrategy`
- `FrameSelectionBatch.validate(max_frames: int, min_interval_ms: int) -> None`
- `FpsChangeStrategy.extract(...) -> FrameSelectionBatch`

**Data contract:** Every `FrameSelection` includes `frame_id`, `timestamp_ms/pts`, `strategy_name`, `strategy_version`, `source=base|change|scene|curvature`, `quality_state`, `score`, `frame_motion_score`, and provenance. `fps_change` takes base FPS samples, adds scene/motion change frames, applies deterministic `min_interval_ms` and `max_frames`, and records discarded candidates with reason. It may consume current segment’s scan signal but never launches a whole-video scan.

**Failure/degrade/retry/rollback:** Registry rejects `xiherag`, `auto`, `hybrid`, unknown names and illegal profiles. Exceeding `max_frames`, non-monotonic timestamps or missing strategy provenance is `frame_strategy_invalid`; no partial frame set is published as ready. A curvestream fallback is not permitted here; it is only allowed when the snapshot explicitly sets `frame_strategy_fallback=explicit_fps_change`, and then the effective strategy/hash changes and a new checkpoint is required.

**Concrete tests:**

- `test_registry_accepts_only_fps_change_and_curvestream`。
- `test_registry_rejects_project_name_and_auto_aliases`。
- `test_fps_change_keeps_base_and_change_provenance`。
- `test_fps_change_enforces_min_interval_and_max_frames`。
- `test_fps_change_does_not_invoke_full_scan`。
- `test_invalid_strategy_output_fails_closed`。

**Steps:**

- [ ] **Step 1: Write registry and strategy tests** using a fake segment decoder and a scan-manifest spy.
- [ ] **Step 2: Run** `pytest tests/frames/test_strategy_registry.py tests/frames/test_fps_change_strategy.py -q`; expected: FAIL because registry/strategy files are absent.
- [ ] **Step 3: Implement the common protocol, strict enum validation, base/change selection and deterministic limits.**
- [ ] **Step 4: Run** the two test files plus `pytest tests/test_curvestream_sampling.py -q`; expected: PASS without changing existing legacy test fixtures.
- [ ] **Step 5: Commit** `git add src/xihevideo_causal_qa/frames src/xihevideo_causal_qa/config.py tests/frames && git commit -m "feat: add explicit fps change frame strategy"`.

### Task 3B.5: 迁入并修复 CurveStream 策略

**Files:**
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\frames\curvestream_strategy.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\providers\curvestream_sampler.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\providers\video_providers.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\frames\test_curvestream_strategy.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\frames\test_provider_strategy_dispatch.py`

**Interfaces:**
- `CurveStreamStrategy.extract(segment: AnalysisWindow, snapshot: ProcessingPolicySnapshot, scan_manifest: ScanManifest) -> FrameSelectionBatch`
- `CurveStreamSampler.sample(frames: Iterable[DecodedFrame], profile: CurveStreamProfile) -> Iterable[CurveDecision]`
- `dispatch_frame_strategy(requested_method: str, snapshot: ProcessingPolicySnapshot) -> tuple[FrameStrategy, EffectiveStrategy]`

**Data contract:** `curvestream` records motion score, curvature score, transition/key state, queue size, max-frame decision, threshold/profile hash and effective strategy. `queue_size`, `max_frames`, `lambda`, `gamma`, `k_transition`, `k_key` must affect output and be included in the profile digest. `effective_strategy_name` may differ from requested only with explicit fallback and a trace reason.

**Failure/degrade/retry/rollback:** Queue overflow, invalid scores, output over cap or strategy mismatch fails closed. Provider must no longer force CurveStream for an explicit `fps_change` request. If CurveStream is unavailable and fallback is not explicitly enabled, return `provider_unavailable`; do not silently switch. If fallback is enabled, create a new effective profile/checkpoint and mark the current attempt non-reusable.

**Concrete tests:**

- `test_curvestream_queue_size_changes_decision_stream`。
- `test_curvestream_max_frames_is_hard_cap`。
- `test_curvestream_scores_and_states_are_persisted`。
- `test_explicit_fps_change_is_not_rewritten_to_curvestream`。
- `test_unavailable_curvestream_requires_explicit_fallback`。
- `test_fallback_changes_effective_profile_and_checkpoint_identity`。

**Steps:**

- [ ] **Step 1: Write tests** with a deterministic sequence of decoded frames and two profiles differing only in queue/max parameters.
- [ ] **Step 2: Run** `pytest tests/frames/test_curvestream_strategy.py tests/frames/test_provider_strategy_dispatch.py -q`; expected: FAIL because production dispatch still forces CurveStream.
- [ ] **Step 3: Implement the adapter around the XiHeRAG algorithm, enforce queue/max/state metadata, and remove forced provider rewriting.**
- [ ] **Step 4: Run** the tests plus `pytest tests/test_curvestream_sampling.py -q`; expected: PASS.
- [ ] **Step 5: Commit** `git add src/xihevideo_causal_qa/frames/curvestream_strategy.py src/xihevideo_causal_qa/providers/curvestream_sampler.py src/xihevideo_causal_qa/providers/video_providers.py tests/frames && git commit -m "feat: make curvestream an explicit production strategy"`.

### Task 3B.6: 编排单视频 pipeline、checkpoint 和 readiness

**Files:**
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\preprocessing\pipeline.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\services\video_analysis_service.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\storage\preprocessing_repository.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\preprocessing\test_preprocessing_pipeline.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\preprocessing\test_long_video_checkpoint.py`

**Interfaces:**
- `prepare_video_revision(revision_id: str, snapshot_id: str) -> PreparedVideo`
- `run_preprocessing(prepared: PreparedVideo, resume_from: Checkpoint | None = None) -> PreprocessingResult`
- `resume_preprocessing(job_id: str, checkpoint_id: str) -> PreprocessingResult`
- `preprocessing_readiness(job_id: str) -> StageReadiness`

**Data contract:** Pipeline stage order is `revision_validate → lightweight_scan → segment_plan → shard_plan → analysis_window → frame_selection`. Each checkpoint stores revision, policy hash, manifest/plan digest, stage, processed shard ordinals, strategy hash, attempt and artifact references. A stage cannot report ready until its required child records and coverage are committed.

**Failure/degrade/retry/rollback:** Retry only idempotent transient stage failures with the same stage key. A corrupt checkpoint, policy hash mismatch or changed timeline starts a new processing revision; it cannot resume old frames. One shard failure marks that shard failed and the job incomplete; it does not mark the whole media absent. Cancellation releases decoder and artifact leases. `basic_ready` remains false until all required stages are terminal and coverage rules pass.

**Concrete tests:**

- `test_pipeline_executes_scan_once_before_segment_and_frame`。
- `test_resume_skips_committed_shards_without_duplicate_frames`。
- `test_changed_profile_invalidates_old_checkpoint`。
- `test_one_failed_shard_does_not_publish_basic_ready`。
- `test_cancel_releases_decoder_and_artifact_leases`。
- `test_partial_scan_keeps_gap_ranges_visible_in_readiness`。

**Steps:**

- [ ] **Step 1: Write pipeline tests** with fake scanner/planner/strategy components and a checkpoint repository.
- [ ] **Step 2: Run** `pytest tests/preprocessing/test_preprocessing_pipeline.py tests/preprocessing/test_long_video_checkpoint.py -q`; expected: FAIL because the orchestrator is absent.
- [ ] **Step 3: Implement stage ordering, idempotency keys, checkpoint resume, cancellation cleanup and readiness aggregation.**
- [ ] **Step 4: Run** `pytest tests/preprocessing tests/frames -q`; expected: PASS with no second full scan on resume.
- [ ] **Step 5: Commit** `git add src/xihevideo_causal_qa/preprocessing/pipeline.py src/xihevideo_causal_qa/services/video_analysis_service.py src/xihevideo_causal_qa/storage/preprocessing_repository.py tests/preprocessing && git commit -m "feat: orchestrate one-pass preprocessing with checkpoints"`.

---

## 阶段退出门禁（Exit Gate）

Phase 3B 完成必须同时满足：

- [x] 同一 revision/snapshot 只执行一次逻辑轻扫；manifest 可校验、复用和重放。
- [x] `optical_flow_mean` 与 `normalized_gray_diff` 的算法、归一化、样本数、median/MAD/P95、coverage/gap 和峰值组均可追踪。
- [x] 峰值先局部极大值、再 P95/robust-z、1 秒合并、2 秒 NMS；不读取正式 `change_threshold`。
- [x] 静态、匀速、突发、压缩噪声、亮度变化和 partial coverage 均有确定性测试；没有峰值不会输出事件不存在。
- [x] `SmartSegmentPlanner` 消费峰值引用但不把峰值直接当事件边界；shard 连续无缺口、window 可跨边界。
- [x] `fps_change` 与 `curvestream` 真实可切换；显式 `fps_change` 不再被 provider 改成 CurveStream。
- [x] `xiherag`、`auto`、`hybrid` 被生产 schema 拒绝；旧值迁移和显式 fallback 有 trace。
- [x] 两种策略都满足统一 `FrameStrategy.extract` 协议；queue/max/score/state/provenance 可检索。
- [x] 参数变化生成新 profile hash、processing revision 并使旧 checkpoint 失效。
- [x] 长视频可从已完成 shard 恢复；任何未完成 required stage 都不会发布 `basic_ready`。
- [x] `pytest tests/preprocessing tests/frames -q` 通过，且没有对业务源码之外的文件产生修改。

Phase 3C 只能读取本阶段发布的 `FrameSelection`、`AnalysisWindow` 和 scan/segment provenance；Phase 3D 只能对本阶段确认为 ready 的 evidence 输入建索引。Phase 2 不得将 motion peak、frame score 或 partial scan 当作 confirmed fact。

## 主计划章节对应

| 本实施计划 | 主计划章节 |
|---|---|
| 策略冻结和输入契约 | §3.1、§7.1、§7.15 |
| 轻量扫描、运动峰值 | §3.2、§3.2.1、§9.4、§10.1、§11 |
| 智能切分、shard/window | §3.3、§3.4、§3.4.1、§9.1、§9.4 |
| 动态抽帧 | §3.6、§9.4、§11、§13 |
| pipeline/readiness | §3.5、§3.7、§7.14、§12.2 |
| 阶段边界 | §8.0 Phase 3、§13 默认决策 |

本文件只规划 Phase 3B 的实现，不修改业务源码，也不改变主计划中 Phase 3A、Phase 3C、Phase 3D、因果 ReAct 或 Agent Runtime 的职责边界。
