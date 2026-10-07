# Phase 5 联调、灰度、回滚与最终发布实施计划

> **Standalone implementation override:** 本阶段在 `E:\code\my\_code\xihevideo_causal_qa` 内实施；旧 XiheVideo/XiHeRAG 仓库保持只读。
>
> **For agentic workers:** 本阶段只能在 Phase 2、3D、4A、4B 退出门禁后执行。它不引入新架构，只验证主计划的生产切换、可观测性和回滚。所有发布动作必须可逆并保留旧 active revision。

**Goal:** 通过离线双写、影子构建、影子 causal ReAct、分租户灰度、指标门禁和回滚 runbook，逐步启用合并后的 Video RAG 与统一 ReAct 能力。

**Architecture:** 新旧链路并行但权威边界不变：旧 active revision 继续提供服务，新 revision/index generation 在 staging 中生成并经 CAS 发布；新 causal flow 只通过 feature flag 和 canary tenant 暴露。任一门禁退化都回到旧非因果路径或结构化 unresolved，绝不回到无门禁回答。

**Tech Stack:** 现有 deployment/feature flag、PostgreSQL/Milvus/object storage、metrics/tracing、人工标注样本、pytest/contract replay、发布 runbook。

## Global Constraints

**2026-10-07 implementation mapping:** Rollout controls are implemented in
`rollout/`, with query/index wiring in `services/rollout_service.py` and
`services/agent_service.py`. The executable query engine remains
`runtime/query_engine.py`; the operational runbook is `docs/rollout-runbook.md`.
Local controls and integration tests do not imply production rollout. Live
PostgreSQL/media object storage, deployment drills and actual named signoffs
remain required by `release-checklist.md` and `release-signoff-template.md`.

- 运行中的 QuerySnapshot 不因 flag 或后台新 revision 改变。
- 新 generation 发布前必须通过 manifest、Milvus queryability、row/digest/schema/过滤字段一致性和 readiness CAS。
- 灰度期间保留旧 active revision、旧答案依赖的 evidence lineage 和 trace。
- 影子路径不能向用户写答案、confirmed 或 causal edge；只写隔离的 shadow artifact/trace。
- 任何技术失败、覆盖缺口或 sufficiency 退化都不能渲染为“事件不存在”。

## 前置依赖与非目标

**前置依赖：** Phase 2、Phase 3A–3D、Phase 4A–4B；主计划 §8.0 Phase 5、§9.7、§10–§12。

**非目标：** 不修改主架构、不重新定义 occurrence 聚合或因果门禁、不删除历史数据、不在未通过签核前全量启用。

**Migration ownership:** Phase 5 独占 `src\xihevideo_causal_qa\migrations\0009_rollout.sql`，只保存发布审计和 release checkpoint；不得重建任何业务表。

## 文件责任地图

| 责任 | Create | Modify | Test |
|---|---|---|---|
| 双写/影子 | `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\rollout\dual_write.py`、`shadow_runner.py` | `src\xihevideo_causal_qa\services\revision_service.py` | `tests\rollout\test_dual_write.py` |
| Feature flags | `src\xihevideo_causal_qa\rollout\flags.py` | `src\xihevideo_causal_qa\config.py` | `tests\rollout\test_flag_isolation.py` |
| 指标与判定 | `src\xihevideo_causal_qa\rollout\gates.py`、`metrics.py` | `src\xihevideo_causal_qa\runtime\telemetry.py` | `tests\rollout\test_rollout_gates.py` |
| Canary/回滚 | `src\xihevideo_causal_qa\rollout\canary.py`、`rollback.py`、`runbook.md` | deployment config | `tests\rollout\test_canary_rollback.py` |
| 数据回填/清理 | `src\xihevideo_causal_qa\rollout\backfill.py`、`reconciliation.py` | `src\xihevideo_causal_qa\services\artifact_gc.py` | `tests\rollout\test_reconciliation.py` |
| 发布签核 | `docs\superpowers\plans\phases\release-checklist.md` | 无 | `tests\rollout\test_release_checklist.py` |

## Feature flag 组合

必须独立控制：

```text
progressive_indexing_enabled
hybrid_video_retrieval_enabled
progressive_causal_qa_enabled
causal_media_enrichment_enabled
new_scheduler_enabled
```

关闭某个 flag 只停止新流量或新构建，不删除已发布 revision、Observation、Occurrence、Evidence、overlay 或 trace。

## 实施任务

### Task 5.1：建立离线双写和数据对账

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\rollout\dual_write.py`、`reconciliation.py`
- Modify: `src\xihevideo_causal_qa\services\revision_service.py`
- Test: `tests\rollout\test_dual_write.py`、`test_reconciliation.py`

**Interfaces:**

```text
build_shadow_revision(video_id, source, policy) -> RevisionBuild
compare_revisions(old_revision, new_revision) -> ReconciliationReport
```

- [ ] Step 1: 用 CFR、VFR、B-frame、长视频和跨 shard fixture 写旧/新 revision 双写测试。
- [ ] Step 2: 实现新 revision 独立 artifact scope、index generation、manifest 和 shadow status。
- [ ] Step 3: 对账 source checksum、timeline monotonicity、scan coverage、frame count、occurrence count、PTS error 和 evidence lineage。
- [ ] Step 4: 测试旧 revision 在新 revision 失败时持续可读。
- [ ] Step 5: 生成差异报告，区分算法差异、coverage gap、技术失败和 stale mismatch。

失败/降级/回滚：双写失败只标记 shadow failed，保持旧 active；不得覆盖旧对象或回写旧 revision 状态。

### Task 5.2：运行影子 occurrence 和影子 causal ReAct

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\rollout\shadow_runner.py`
- Modify: `src\xihevideo_causal_qa\query\QueryEngine.py`、`src\xihevideo_causal_qa\events\occurrence_aggregator.py`
- Test: `tests\rollout\test_shadow_react.py`

**Interfaces:**

```text
run_shadow_preprocess(video_revision) -> ShadowOccurrenceReport
run_shadow_query(request, snapshot) -> ShadowAnswerTrace
```

- [ ] Step 1: 以人工标注和主计划 §9.1 的 18 项 fixture 运行新 occurrence 聚合，不向 canonical answer 写入。
- [ ] Step 2: 影子 causal ReAct 记录 localization-first、Query+Seed 分支、验证、causal packet、sufficiency 和拟答，但只写 shadow trace。
- [ ] Step 3: 比较跨 shard 合并、重复折叠、独立 occurrence、主体区分、PTS 误差和 unresolved 比例。
- [ ] Step 4: 测试影子 provider/索引不可用不会影响线上旧路径。
- [ ] Step 5: 确认 shadow trace 可 replay、可脱敏、可关联到 revision/index generation。

失败/降级/回滚：影子路径任何异常隔离到 shadow namespace；禁止影响线上 QueryEngine 的工具池、预算或答案。

### Task 5.3：实现 feature flag、canary tenant 和流量分配

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\rollout\flags.py`、`canary.py`
- Modify: `src\xihevideo_causal_qa\config.py`、`src\xihevideo_causal_qa\services\agent_service.py`
- Test: `tests\rollout\test_flag_isolation.py`、`test_canary_rollback.py`

**Interfaces:**

```text
resolve_rollout_context(request) -> RolloutContext
should_use_new_path(context) -> bool
```

- [ ] Step 1: 测试每个 flag 单独开关、租户 allowlist、百分比稳定 hash、emergency off 和运行中 snapshot 固定。
- [ ] Step 2: 实现 canary tenant、request/tenant/video 级审计和旧路径回落条件。
- [ ] Step 3: 验证关闭 embedding flag 仍走 locator→verify，不跳过验证；关闭 causal flag 不影响 general QA。
- [ ] Step 4: 测试新 revision 发布后旧 query 不切换，新 query 只读取允许的 active generation。
- [ ] Step 5: 记录每个答案使用的 flag snapshot。

失败/降级/回滚：flag 服务不可用采用 fail-closed 默认；causal flag 不得默认开启；紧急关闭停止新流量但不中断已冻结 query。

### Task 5.4：实现指标门禁、告警和自动回滚判定

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\rollout\metrics.py`、`gates.py`
- Modify: `src\xihevideo_causal_qa\runtime\telemetry.py`
- Test: `tests\rollout\test_rollout_gates.py`

**Interfaces:**

```text
compute_rollout_metrics(window, scope) -> RolloutMetrics
check_release_gates(metrics, baseline) -> GateReport
```

必须监控：`localization_first_rate`、embedding use/skip/forced/unavailable、动态候选合格率、probe expansion/truncation、验证通过率、fallback 使用率、before/target/after coverage、sufficiency 分布、unresolved、跨 shard occurrence、duplicate collapse、PTS error、queue/lease/cancel latency、Milvus readiness 和 CAS conflict。

- [ ] Step 1: 为每个指标写正常、阈值边界、缺失数据和高基数标签测试。
- [ ] Step 2: 实现按 tenant/video/revision/policy 聚合，成员 ID 只进 trace。
- [ ] Step 3: 实现 gate：数据不可用、技术失败增加或 final claim provenance 断链均不能判定通过。
- [ ] Step 4: 测试任一关键门禁退化触发 pause/rollback，而不是自动放宽阈值。
- [ ] Step 5: 输出可审计 GateReport 和告警 reason code。

失败/降级/回滚：指标采集不可用时暂停扩大流量；不以“没有指标”当作通过。

### Task 5.5：实现回滚、旧 revision 保留和数据修复 runbook

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\rollout\rollback.py`、`runbook.md`
- Modify: `src\xihevideo_causal_qa\services\revision_service.py`、`artifact_gc.py`
- Test: `tests\rollout\test_canary_rollback.py`、`test_reconciliation.py`

**Interfaces:**

```text
rollback_active_revision(scope, reason) -> RollbackResult
freeze_new_generation(scope) -> None
repair_orphan_artifacts(scope, dry_run=True) -> RepairReport
```

- [ ] Step 1: 测试新 generation schema/PTS/recall/sufficiency 退化时切回旧 active pointer。
- [ ] Step 2: 实现停止新流量、保留运行中 frozen query、冻结新 generation、恢复旧 revision 的顺序。
- [ ] Step 3: 验证旧 occurrence/evidence/trace 可读取，新 shadow artifact 进入待清理队列。
- [ ] Step 4: 对 orphan PostgreSQL row、Milvus row、object artifact 做 dry-run reconciliation，再执行引用保护清理。
- [ ] Step 5: 记录 rollback reason、operator、scope、旧/新 generation 和恢复结果。

失败/降级/回滚：回滚本身失败时锁定 active pointer、暂停新流量并进入人工 reconcile；不得删除旧 active 数据以“强制回滚”。

### Task 5.6：执行最终联调、签核和发布 DoD

**Files:**

- Create: `docs\superpowers\plans\phases\release-checklist.md`、`release-signoff-template.md`
- Test: `tests\rollout\test_release_checklist.py`

**Interfaces:**

```text
validate_release_candidate(candidate) -> ReleaseDecision
```

- [ ] Step 1: 运行 Phase 0–4 全部单元、契约、18 项 occurrence、ReAct、向量、运行时和 rollout 测试。
- [ ] Step 2: 验证 PostgreSQL/Milvus/object storage 职责、manifest/generation/CAS、Query+Seed 双路、Milvus 故障关闭。
- [ ] Step 3: 验证 causal 第一个外部调用 localization、无 seed expansion=0、验证和 sufficiency final gate。
- [ ] Step 4: 验证 `fps_change|curvestream` 策略、轻扫运动峰值 P95/robust-z、跨 shard PTS 和多视频恢复。
- [ ] Step 5: 完成 canary、pause、rollback 演练并由架构、运行、数据和安全负责人签核。

失败/降级/回滚：任一必需项未通过，候选保持 blocked；只能修复后重跑，不得用人工备注替代自动化证据。

## 阶段退出门禁

- [ ] 双写、影子 occurrence、影子 causal ReAct 不影响旧线上答案。
- [ ] canary/flag 可单独开启和关闭，运行中 query 保持 snapshot 固定。
- [ ] 指标、trace、manifest、generation、revision 和 answer claim provenance 可关联。
- [ ] 关键门禁退化能暂停扩流并回滚至旧 active revision；回滚不删除历史 lineage。
- [ ] Milvus 不可用、projection pending、provider failure、coverage gap 不会变成否定答案。
- [ ] Phase 0–4 退出报告、灰度报告、回滚演练、release sign-off 和最终 DoD 已归档。

## 主计划对应关系

对应主计划 §8.0 Phase 5、§9.7、§10.1–§10.3、§11、§12.1–§12.2、§13 默认决策。
