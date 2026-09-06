# Phase 0 契约与基线冻结实施计划

> **Standalone implementation override:** 本文已迁移到独立仓库并获准执行。所有路径均相对 `E:\code\my\_code\xihevideo_causal_qa`，旧 XiheVideo/XiHeRAG 仓库保持只读。
>
> **For agentic workers:** 必须逐任务使用 `subagent-driven-development` 或 `executing-plans`，每个任务先写失败测试，再实现，再验证。

**Goal:** 在任何生产实现前冻结跨阶段对象、状态、错误、存储、版本和回放契约，使后续阶段可以并行开发且不会发生语义漂移。

**Architecture:** 契约集中在 `src/xihevideo_causal_qa` 的 causal、retrieval、media 和 storage 边界；Milvus 是实际向量权威，PostgreSQL 只保存逻辑记录和状态，对象存储保存媒体。Phase 0 不执行模型、FFmpeg 或 Milvus 业务调用，只建立 typed schema、migration runner、契约 fixture 和兼容矩阵。

**Tech Stack:** Python typing/dataclasses 或现有 schema 框架、PostgreSQL migration DSL、Milvus schema manifest、pytest、JSON fixture、SHA-256 digest。

## Global Constraints

- 全局时间使用原视频 PTS 的半开区间 `[start_ms, end_ms)`。
- 每个对象绑定 `video_id/source_checksum/revision_id/timeline_version/provenance`；索引对象额外绑定 `base_index_revision/index_generation`。
- `ActionObservation` 是 append-only 观察；`EventOccurrence` 才是回答与因果推理单元。
- Localization seed、verified occurrence、search coverage、verifier exclusion 与 absence proof authority 必须由同一受信 `Phase0AuthorityRoot` 按 QuerySnapshot/trace 创建；叶子 authority 禁止公开构造。
- `QuerySnapshot.original_user_query_text` 不能被 rewrite 替换；Query 与每个 `RetrievalSeedSpan` 独立编码、召回、校准和排名。
- PostgreSQL schema 不得包含实际浮点向量数组；Milvus 不 ready 时不得写回 SQLite/LEANN/sidecar。

## 前置依赖与非目标

**前置依赖：** 无；主计划 §1、§2、§5、§6、§7、§8.0、§12.1。

**非目标：** 不实现 provider、模型、FFmpeg 解码、ANN 查询、Agent loop 或生产领域表；只执行 `0001_contract_baseline.sql` 的契约目录 bootstrap，不改变智能切分、动态抽帧、occurrence 聚合规则。

## Migration ownership

- Phase 0 独占 `src\xihevideo_causal_qa\migrations\0001_contract_baseline.sql`。
- `src\xihevideo_causal_qa\services\migrations.py` 是稳定 runner；后续阶段只新增自己的 SQL resource，不修改 runner 或既有 migration。
- 完整版本分配见 `..\2026-09-05-xihevideo-causal-qa-migration-ownership.md`。

## 文件责任地图

| 责任 | Create | Modify | Test |
|---|---|---|---|
| 公共契约 | `src\xihevideo_causal_qa\query\causal\contracts.py`、`src\xihevideo_causal_qa\services\revision_contracts.py` | `src\xihevideo_causal_qa\query\causal\__init__.py` | `tests\causal\test_contracts.py`、`tests\media\test_revision_scope_contract.py` |
| 检索 port | `src\xihevideo_causal_qa\services\embedding_retrieval_service.py`、`src\xihevideo_causal_qa\retrieval\contracts.py` | `src\xihevideo_causal_qa\services\__init__.py` | `tests\retrieval\test_retrieval_contracts.py`、`test_query_seed_contract.py` |
| 版本/存储契约 | `src\xihevideo_causal_qa\services\index_manifest_contracts.py`、`services\migrations.py`、`migrations\0001_contract_baseline.sql` | 无 | `tests\indexing\test_storage_contract.py`、`test_migrations.py` |
| Trace/错误 | `src\xihevideo_causal_qa\runtime\trace_contracts.py`、`runtime\errors.py` | `src\xihevideo_causal_qa\runtime\__init__.py` | `tests\runtime\test_trace_contracts.py` |
| Artifact 共享边界 | `src\xihevideo_causal_qa\storage\artifact_contracts.py` | `src\xihevideo_causal_qa\storage\__init__.py` | `tests\storage\test_artifact_contracts.py` |
| Batch 2 invocation/retention 共享边界 | `src\xihevideo_causal_qa\tools\causal\invocation_contracts.py`、Phase 0 `ArtifactRetentionReader`/`ArtifactRetentionSnapshot` | `src\xihevideo_causal_qa\storage\artifact_contracts.py` | `tests\contract\test_batch2_shared_contracts.py` |
| Fixture/兼容 | `tests\fixtures\phase0_contract_fixtures.py`、`schema_compatibility.json` | 无 | `tests\contract\test_phase0_compatibility.py` |

## Interfaces and data contracts

必须冻结以下接口名和字段语义；具体 Python 类型遵循现有项目的 schema 风格：

```text
validate_phase_transition(current: CausalPhase, action: str) -> TransitionDecision
validate_tool_observation(role: CausalRole, payload: Mapping) -> ObservationValidation
validate_revision_scope(context: ScopeContext, object_scope: ScopeContext) -> None
validate_index_visibility(record: EmbeddingRecord, manifest: IndexManifest) -> None
build_query_snapshot(request: QueryRequest, policy: PolicySnapshot) -> QuerySnapshot
```

`EmbeddingRecord` 只含 `embedding_record_id`、Milvus `vector_primary_key`、模型/维度/metric/normalization、scope、generation、状态、provenance；禁止 `vector: list[float]`。`IndexManifest` 必须含 collection/partition、row_count、digest、schema_version、generation、readiness。`EmbeddingDecision` 必须区分 `requested_policy` 与 `effective_policy`。每个 `QueryTraceEvent` 必须绑定 `query_snapshot_id`，`QueryTrace` 必须记录 Decision/Action/Observation 引用，不保存模型私有思维链。

状态和错误至少包含：`pending/running/succeeded/failed_retryable/failed_terminal/cancelled`、`provider_unavailable/not_indexed/partial/searched_complete/stale/invalid/orphaned`、`causal_capability_unavailable/localization_unavailable/embedding_before_localization/candidate_unverified/causal_evidence_incomplete/sufficiency_failed`。

## 实施任务

### Task 0.1：建立跨域身份、版本和时间轴 schema

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\services\revision_contracts.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\query\causal\contracts.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\media\test_revision_scope_contract.py`

**Interfaces:**

- Consumes: `video_id`、source checksum、policy snapshot、timeline metadata。
- Produces: `OriginalVideoRevision`、`ProcessingPolicySnapshot`、`ScopeContext`、`GlobalTimeSpan`。

- [ ] Step 1: 写失败测试，覆盖 local span 被当作 answer span、跨 checksum 合并、闭区间端点和缺少 timeline version。
- [ ] Step 2: 运行 `pytest tests/media/test_revision_scope_contract.py -q`，预期因类型/校验器不存在而失败。
- [ ] Step 3: 实现不可变字段、半开区间校验和 revision scope 比较；`revision_id` 不允许原地复用。
- [ ] Step 4: 重新运行测试，并补 CFR/VFR、负时间、`start_ms >= end_ms` 和 stale revision 场景。
- [ ] Step 5: 记录 schema version 和 fixture digest；禁止把 PhysicalSegment local time 暴露给答案接口。

失败/降级/回滚：缺 checksum、timeline 或 scope mismatch 直接 `invalid/revision_mismatch`；不得尝试“最佳努力”合并。修订契约时增加 schema version，旧 revision 继续只读。

### Task 0.2：冻结 causal role、phase transition 和错误码

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\runtime\errors.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\query\causal\contracts.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\causal\test_phase_transition_contract.py`

**Interfaces:**

- Consumes: canonical role/tool alias、阶段表。
- Produces: `CausalPhase`、`CausalRole`、`TransitionDecision`、`ErrorCode`。

合法主干必须是 `intent_ready → localization_planning → anchor_localize → anchor_rank → embedding_decision → anchor_confirm → selected_anchor → temporal_expand → evidence_assemble → sufficiency_decision → answer_compose|unresolved`，并显式表达 `expand_similar_occurrences` 和一次 `query_only_fallback`。`embedding_before_localization`、验证开始后的扩展、模型直接触发 `answer_compose` 均拒绝。

- [ ] Step 1: 为每个合法/非法边写参数化失败测试。
- [ ] Step 2: 运行 `pytest tests/causal/test_phase_transition_contract.py -q`，确认非法边全部暴露。
- [ ] Step 3: 实现不可变转移表、错误码和 role 缺失诊断。
- [ ] Step 4: 验证 alias 不改变 phase、ACL、budget 或输出字段；未知 alias 失败关闭。
- [ ] Step 5: 保存 transition matrix digest，供 Phase 1/2 集成测试引用。

失败/降级/回滚：状态不明或 schema 缺字段返回 `failed_terminal`；不得退回通用工具池回答。契约升级采用新 version，旧 trace 仍可 replay。

### Task 0.3：冻结存储、向量映射和 generation manifest

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\services\index_manifest_contracts.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\services\migrations.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\migrations\0001_contract_baseline.sql`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\indexing\test_migrations.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\indexing\test_storage_contract.py`

**Interfaces:**

- Consumes: EmbeddingRecord、Milvus collection schema、object storage URI。
- Produces: `VectorIndexEntry`、`IndexManifest`、`BaseIndexRevision`、visibility/CAS contract。

明确三方职责：PostgreSQL 保存逻辑记录、manifest、状态和血缘；Milvus 保存实际 float vector、ANN 和过滤字段；对象存储保存视频、片段、帧、音频和证据。唯一映射为 `EmbeddingRecord → vector_primary_key`，ready 之前必须校验 row count、digest、schema、model、dimension、normalization、metric、filter fields、generation 和 queryable health。

- [ ] Step 1: 写 schema contract 测试，断言 PostgreSQL model 中没有 vector array/JSON float 字段。
- [ ] Step 2: 写 generation 不一致、重复 primary key、孤儿 vector、manifest 未 ready 的失败 fixture。
- [ ] Step 3: 实现 typed 逻辑记录、唯一映射校验和 CAS 状态机（`building → validating → ready|failed`）；`0001` 只建立 contract catalog，不抢占后续领域表。
- [ ] Step 4: 运行 `pytest tests/indexing/test_storage_contract.py -q`。
- [ ] Step 5: 写出旧 active generation 保留规则，发布失败只保留旧 active pointer。

失败/降级/回滚：Milvus unavailable/projection pending 时禁止写本地 fallback；新 generation 校验失败时 active generation 不变，异步清理未引用对象。

### Task 0.4：冻结 Query+Seed、EmbeddingDecision 和 trace envelope

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\services\embedding_retrieval_service.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\retrieval\contracts.py`、`E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\runtime\trace_contracts.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\retrieval\test_query_seed_contract.py`、`tests\runtime\test_trace_contracts.py`

**Interfaces:**

- Consumes: `QuerySnapshot`、`RetrievalSeedSpan`、`AdaptiveCandidatePolicy`。
- Produces: `EmbeddingDecision`、`CandidateSpan`、`QueryTraceEvent`。

冻结 query/seed 每一分支的 `raw_score/calibrated_score/rank/channel_votes/best_score/dynamic_threshold/eligibility_ref`；原始 Query 必须从 snapshot 注入，seed 必须来自 localization observation。固定 `K` 仅为资源上限；候选策略是 `max(absolute_floor, best_score * relative_ratio)`，seed vote 有 cap。

- [ ] Step 1: 写测试证明 rewrite 不能替代原始 Query、selected anchor 不能伪装 seed、跨 model/generation 不能比较分数。
- [ ] Step 2: 运行检索契约测试并确认失败。
- [ ] Step 3: 实现字段分离、兼容性校验和 trace digest。
- [ ] Step 4: 测试 probe 扩展、qualified-but-not-scheduled、partial coverage 和 seed branch failure 保留 query branch。
- [ ] Step 5: 将 contract version 写入 fixture compatibility matrix。

失败/降级/回滚：无合格 seed 时决策为 `unavailable`，handler 调用次数必须为 0；校准器失效时该分支失败关闭，不把 raw distance 当相似度。

### Task 0.5：建立跨阶段 fixture 和基线门禁

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\tests\fixtures\phase0_contract_fixtures.py`、`tests\fixtures\schema_compatibility.json`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\contract\test_phase0_compatibility.py`

**Interfaces:**

- Consumes: Tasks 0.1–0.4 的 schema 和 digest。
- Produces: 所有后续阶段可导入的合法、非法、stale、partial、unavailable fixture。

- [ ] Step 1: 为 happy path、跨 revision、Milvus projection pending、causal missing role、embedding-before-localization 建立 fixture。
- [ ] Step 2: 运行 `pytest tests/contract/test_phase0_compatibility.py -q`。
- [ ] Step 3: 加入 schema version compatibility matrix，明确可读旧版本和拒绝写入版本。
- [ ] Step 4: 运行冻结 Phase 0 套件并生成 JUnit 与 machine-readable report；该冻结命令必须通过 `--deselect` 排除读取报告自身的 `test_machine_readable_phase0_report_archives_versions_and_digests`，避免 JUnit 哈希自引用。
- [ ] Step 5: 由架构评审确认每个字段只有一个语义。

失败/降级/回滚：fixture digest 不一致阻止下游阶段；不允许通过删除失败 fixture 来“修复”门禁。

## 阶段退出门禁

- [ ] 合法/非法 phase 转移、role 和 alias 均有自动化测试。
- [ ] PostgreSQL contract 不含实际浮点向量；Milvus mapping、manifest readiness 和 active CAS 可表达。
- [ ] Query 与 Seed 的独立字段、兼容性门禁、动态阈值和 seed vote cap 已冻结。
- [ ] 所有对象具备 revision/timeline/provenance；local time 不会泄漏到答案。
- [ ] replay envelope 不依赖 provider；技术失败不会被表达为 `event_absent`。
- [ ] 叶子 authority 只能由 `Phase0AuthorityRoot` 创建并登记；absence proof 同时绑定 query snapshot、run、trace、scope、span、index 和 evidence。
- [ ] `0001_contract_baseline.sql` 在干净数据库、重复执行、历史 checksum mismatch 和未知版本场景均通过。
- [ ] Phase 0 测试报告、schema digest 和评审记录已归档。
- [ ] JUnit 与报告生成后，单独运行归档校验测试；随后运行不写 JUnit 的完整 Phase 0 suite，确认归档校验也在最终回归中通过。
- [ ] `FacadeInvocationRequest/Outcome/FacadeInvoker` 与 `ArtifactRetentionReader/Snapshot` 由 Phase 0 冻结，Batch 2 分支只消费、不修改。
- [ ] `uv run pytest tests/media tests/causal tests/retrieval tests/indexing tests/runtime tests/storage tests/contract -q` 全部通过且 JUnit artifact 与报告 SHA-256 一致。

## 主计划对应关系

对应主计划 §1.2–§1.4、§2、§5.1、§5.4–§5.7、§6.1–§6.4、§7.1–§7.5、§7.13–§7.17、§8.0 Phase 0、§9.2–§9.7、§10.3、§12.1。
