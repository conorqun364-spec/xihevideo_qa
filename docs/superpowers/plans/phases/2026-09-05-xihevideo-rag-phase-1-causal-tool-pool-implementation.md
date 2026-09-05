# Phase 1 Causal 工具池与能力过滤实施计划

> **Standalone implementation override:** 本阶段在 `E:\code\my\_code\xihevideo_causal_qa` 内实施，旧 XiheVideo/XiHeRAG 仓库保持只读。
>
> **For agentic workers:** 必须先执行 Phase 0 的契约门禁。每个任务按“失败测试 → 最小实现 → 集成测试 → 故障验证”执行。

**Goal:** 让生产 registry 真正提供 localization、verification、causal_evidence、sufficiency 四类能力，并让测试工具池与生产工具池使用同一套 canonical facade 契约。

**Architecture:** 保留 XiheVideo 的 `AgentService + QueryEngine` 作为唯一调用入口。新增 facade 只做契约适配和权限/版本校验，不生成答案、不提升事实等级。XiHeRAG 的检索能力通过 `EmbeddingRetrievalService` port 注入 `search_video_embeddings` 和 `expand_similar_occurrences`，不迁移 XiHeRAG 的 Agent 或回答循环。

**Tech Stack:** Python Tool/ToolSpec、XiheVideo registry/executor、provider adapter、PostgreSQL scope lookup、Milvus health probe、pytest、contract fixtures。

## Global Constraints

- canonical tool 名称固定为 `locate_video_candidates`、`search_video_embeddings`、`expand_similar_occurrences`、`verify_video_candidate`、`refine_span_boundary`、`retrieve_causal_evidence`、`search_temporal_evidence`、`check_causal_sufficiency`。
- alias 只能映射名称，不能扩大 phase、ACL、预算、输入字段或输出字段。
- 因果任务能力检查必须同时满足 localization、verification、causal_evidence；缺任一 role 都返回 `causal_capability_unavailable`。
- 定位工具输出 `LocalizationObservation + RetrievalSeedSpan`，不是 confirmed anchor；检索工具只能输出 CandidateSpan。
- handler 不得接受模型提交的 tenant、revision、generation、任意 top_k、absolute floor 或最终答案字段；可信上下文注入这些值。
- provider unavailable、not indexed、partial、timeout 只能形成技术/覆盖缺口，不得形成 `event_absent`。
- Phase 1 must not modify `runtime\errors.py`; Batch 2 错误码和 artifact 类型由已评审 Phase 0 基线提供。
- `tools\causal\facade_executor.py` 每次只执行一次 facade 调用；timeout、retry、cancellation、attempt ledger 和唯一终态属于 Phase 4A。

## 前置依赖与非目标

**前置依赖：** Phase 0 全部退出门禁；主计划 §4.2、§6.1–§6.4、§9.3。

**非目标：** 不实现统一 ReAct 状态机、实际 occurrence 聚类、真实向量 ANN 算法或答案渲染；这些由 Phase 2、3C、3D 负责。

**Migration ownership:** Phase 1 明确无数据库 schema 所有权，不得创建或修改任何 `migrations/*.sql`，也不得修改稳定 migration runner。

## 文件责任地图

| 责任 | Create | Modify | Test |
|---|---|---|---|
| ToolSpec/角色 | `src\xihevideo_causal_qa\tools\base.py`、`tools\causal\tool_specs.py`、`tools\causal\contracts.py` | 无 | `tests\causal\test_tool_specs.py` |
| Facade | `src\xihevideo_causal_qa\tools\causal\localization_facade.py`、`embedding_facade.py`、`verification_facade.py`、`evidence_facade.py`、`facade_executor.py`、`adapters\*.py` | 无 | `tests\causal\test_causal_facades.py`、`test_localization_facade.py`、`test_verification_evidence_facades.py` |
| Registry | `src\xihevideo_causal_qa\tools\registry.py` | 无 | `tests\causal\test_production_registry.py` |
| 能力过滤 | `src\xihevideo_causal_qa\query\causal\capability_filter.py`、`src\xihevideo_causal_qa\query\intent_router.py` | 无 | `tests\causal\test_capability_filter.py` |
| 结果校验 | `src\xihevideo_causal_qa\query\causal\observation_validator.py`、`src\xihevideo_causal_qa\tools\causal\facade_executor.py` | 无 | `tests\causal\test_observation_validation.py` |
| health/降级 | `src\xihevideo_causal_qa\services\causal_capability_health.py` | 无 | `tests\causal\test_capability_health.py` |

## Interfaces

```text
assemble_causal_tool_pool(context: ToolUseContext) -> ToolPool
filter_tools_for_intent(intent: Intent, tools: ToolPool) -> CapabilityReport
resolve_canonical_tool(name_or_alias: str) -> CanonicalToolRef
execute_causal_facade(call: ToolCall, context: TrustedQueryContext) -> ToolResult
validate_causal_observation(tool: CanonicalToolRef, result: ToolResult) -> ObservationValidation
```

`execute_causal_facade` 是单次 invocation boundary：解析并校验一个调用、执行 handler 一次、返回 typed outcome。它不拥有 retry/deadline/cancellation/ledger。共享边界以 `..\2026-09-05-xihevideo-causal-qa-batch2-interface-ownership.md` 为准。

每个 ToolSpec 必须声明 `canonical_name`、`aliases`、`role`、`allowed_phases`、`input_schema_version`、`output_schema_version`、`timeout_ms`、`resource_class`、`idempotency_key_fields`、`retry_policy`、`evidence_kind`、`revision_policy` 和 `projection_version`。

## 实施任务

### Task 1.1：定义 canonical ToolSpec 与 alias 解析

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\tools\causal\tool_specs.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\tools\base.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\tools\causal\contracts.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\causal\test_tool_specs.py`

**Interfaces:**

- Consumes: Phase 0 `CausalRole`、phase matrix、错误码。
- Produces: `CanonicalToolSpec`、`CanonicalToolRef`、`resolve_canonical_tool()`。

- [ ] Step 1: 写参数化测试，覆盖 canonical 名称、用户轨迹 alias、未知 alias、重复 alias 和 alias ACL 扩大。
- [ ] Step 2: 运行 `pytest tests/causal/test_tool_specs.py -q`，确认现有 ToolSpec 不具备 role/phase 字段。
- [ ] Step 3: 为八个 canonical tools 写显式 spec；`final_answer` 记录为代码动作而非 tool。
- [ ] Step 4: 实现 resolver，使 alias 只返回 canonical ref，不复制或修改 spec。
- [ ] Step 5: 验证 schema version、timeout、resource class 和 retry policy 进入审计记录。

失败/降级/回滚：spec 缺 role/phase/schema 时注册失败关闭；未知 alias 返回 `unknown_tool_alias`，不回退到同义 generic tool。

### Task 1.2：实现 localization facade 和专业工具适配器

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\tools\causal\localization_facade.py`
- Create: `src\xihevideo_causal_qa\tools\causal\adapters\action_adapter.py`、`task_adapter.py`、`object_adapter.py`、`ocr_adapter.py`、`asr_adapter.py`、`sound_adapter.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\causal\test_localization_facade.py`

**Interfaces:**

```text
locate_video_candidates(request: LocalizationRequest, context: TrustedQueryContext) -> LocalizationResult
```

输入由服务端注入 `QuerySnapshot`、scope、revision、timeline 和允许的 locator roles；输出每个候选的 `LocalizationObservation`、`RetrievalSeedSpan`、coverage、provenance、raw source scores 和 adapter status。

- [ ] Step 1: 为动作、任务、对象、OCR、ASR、声音各写一个 provider fixture 和缺失 provider fixture。
- [ ] Step 2: 测试 facade 能并行收集独立观察但按 canonical source/时间稳定排序。
- [ ] Step 3: 实现 normalization、role 内 RRF/NMS 和 seed 质量检查；禁止把任一 raw score 直接变成 confirmed。
- [ ] Step 4: 测试主体/客体、时间线、coverage 和 source checksum 缺失时的拒绝。
- [ ] Step 5: 验证 partial provider 只产生 gap，不抹掉其他 locator 的有效 seed。

失败/降级/回滚：单个 locator timeout 记录 provider gap；所有 localization role 不可用才返回 `localization_unavailable`。不得用 generic `get_evidence` 冒充 localization。

### Task 1.3：接入无答案权的 embedding facade

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\tools\causal\embedding_facade.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\services\embedding_retrieval_service.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\retrieval\test_embedding_tool_contract.py`

**Interfaces:**

```text
search_video_embeddings(request: EmbeddingSearchRequest, context: TrustedQueryContext) -> CandidateSearchResult
expand_similar_occurrences(request: ExpansionRequest, context: TrustedQueryContext) -> CandidateSearchResult
```

服务端从 `QuerySnapshot.original_user_query_text` 注入原始 Query；只接受来自同一 snapshot 的合格 seed id。输出仅允许 `CandidateSpan`、branch score、dynamic threshold、coverage、truncation、provenance；禁止 `confirmed`、`causal_edge`、`event_status` 和答案字段。

- [ ] Step 1: 写测试证明没有合格 seed 时 handler 计数为 0；selected anchor、rewrite 和相似帧不能伪装 seed。
- [ ] Step 2: 写跨 tenant/video/revision/generation、模型维度和 metric 不一致的拒绝 fixture。
- [ ] Step 3: 实现 facade 到 `EmbeddingRetrievalService` port 的委托，并把可信 scope 和 policy 注入。
- [ ] Step 4: 验证 seed branch failure 不删除 query branch 候选，raw score 与 calibrated score 分离。
- [ ] Step 5: 记录每次调用的 `query_snapshot_id/original_query_digest/index_generation`。

失败/降级/回滚：Milvus unavailable 或 contract mismatch 返回 `unavailable/degraded_retrieval`；保留 locator seed 进入验证或返回 unresolved，禁止 SQLite/LEANN 生产回退。

### Task 1.4：实现 verification、boundary 和 causal evidence facade

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\tools\causal\verification_facade.py`
- Create: `src\xihevideo_causal_qa\tools\causal\evidence_facade.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\causal\test_verification_evidence_facades.py`

**Interfaces:**

```text
verify_video_candidate(request: CandidateVerificationRequest, context: TrustedQueryContext) -> VerificationAggregate
refine_span_boundary(request: BoundaryRequest, context: TrustedQueryContext) -> BoundaryRefinementResult
retrieve_causal_evidence(request: CausalEvidenceRequest, context: TrustedQueryContext) -> CausalEvidencePacket
search_temporal_evidence(request: TemporalEvidenceRequest, context: TrustedQueryContext) -> TemporalEvidenceResult
check_causal_sufficiency(packet: CausalEvidencePacket, context: TrustedQueryContext) -> SufficiencyDecision
```

字段写入白名单必须互斥：verifier 可写 event status/fields/conflicts/evidence refs，不可写时间；boundary refiner 可写 start/end/precision，不可写事件语义；evidence facade 不可写 sufficiency 或 answer。

- [ ] Step 1: 为越权字段写失败测试（verifier 写 start、refiner 写 event_type、evidence 写 answer）。
- [ ] Step 2: 实现 schema validator，批量字段任一越权则整批拒绝。
- [ ] Step 3: 接入现有 VLM/track/audio provider adapter，所有结果绑定 revision/timeline/provenance。
- [ ] Step 4: 测试 provider partial、冲突、边界粗粒度和 causal packet 缺 before/after 的情况。
- [ ] Step 5: 验证 `check_causal_sufficiency` 可由代码调用且不会触发新的召回。

失败/降级/回滚：验证失败保留 `unresolved` 候选；边界失败保留 confirmed coarse 事实但禁止精确时间/依赖精度的因果声明；evidence gap 不得转为无原因。

### Task 1.5：把 facade 注册到生产 registry

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\tools\registry.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\query\causal\capability_filter.py`
- Create: `src\xihevideo_causal_qa\query\intent_router.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\causal\test_production_registry.py`、`test_capability_filter.py`

**Interfaces:**

```text
assemble_causal_tool_pool(context) -> ToolPool
filter_tools_for_intent(intent, tools) -> CapabilityReport
```

- [ ] Step 1: 写真实 `assemble_tool_pool()` 测试，禁止仅靠测试动态注入 facade。
- [ ] Step 2: 让 causal intent 按 role 检查 localization、verification、causal_evidence，并保留 sufficiency code path。
- [ ] Step 3: 保证普通 `general` intent 仍使用旧过滤规则，不把 causal tools 泄漏给非因果请求。
- [ ] Step 4: 测试缺 role、provider health failed、ACL denied、tool alias 重复和 capability report 的具体缺失列表。
- [ ] Step 5: 运行生产 registry snapshot，确认 canonical tool、role、phase、schema version 和 health 都可审计。

失败/降级/回滚：缺任一硬 role 返回 `causal_capability_unavailable`；不得自动扩大 allowlist、换 generic tool 或跳过验证。

### Task 1.6：建立观察结果校验与能力健康门禁

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\query\causal\observation_validator.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\services\causal_capability_health.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\tools\causal\facade_executor.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\causal\test_observation_validation.py`、`test_capability_health.py`

**Interfaces:**

```text
validate_causal_observation(spec, result, context) -> ObservationValidation
preflight_causal_capabilities(context) -> CapabilityHealthReport
```

- [ ] Step 1: 测试 `status=succeeded` 但缺 required field、coverage、seed、anchor 或 source ref 时拒绝推进。
- [ ] Step 2: 在单次 facade invocation 中执行 alias、permission、phase、input schema、trusted-context 注入和 output validation；handler 最多调用一次并返回 typed outcome。
- [ ] Step 3: 实现 health TTL、provider version、index readiness 和 role availability 快照。
- [ ] Step 4: 测试健康快照过期、单 provider 故障和 handler exception；retry/retry exhaustion 只在 Phase 4A runtime fixture 中验证。
- [ ] Step 5: 将 capability report 和 observation validation 交给调用方写入 QueryTrace；facade executor 自身不写 durable ledger 终态。

失败/降级/回滚：早期拒绝必须返回可持久化的 typed outcome，Phase 4A 负责唯一 durable terminal；缺 schema 不得推进 phase；health snapshot 不一致时重新 preflight，不能静默继续。

## 阶段退出门禁

- [ ] 生产 registry 真实包含全部 canonical causal tools，测试不再依赖仅测试动态注入。
- [ ] causal intent 缺 localization、verification 或 causal_evidence 任一 role 时稳定返回 `causal_capability_unavailable`。
- [ ] alias 不扩大权限；generic `get_evidence/search_events` 不能冒充验证或因果证据。
- [ ] `expand_similar_occurrences` 无合格 seed 时 handler 调用计数为 0。
- [ ] embedding/locator 输出不能包含 confirmed、causal edge 或 final answer。
- [ ] verifier/refiner/evidence 字段越权整批失败关闭；provider 技术失败保留 coverage gap。
- [ ] registry snapshot、health report、契约测试报告和故障回归结果已归档。
- [ ] Git diff 中不存在 Phase 1 对 `src/xihevideo_causal_qa/migrations/` 或 migration runner 的修改。
- [ ] Git diff 中不存在 Phase 1 对 `runtime/errors.py`、`runtime/tool_executor.py` 或 `storage/artifact_contracts.py` 的修改。

## 主计划对应关系

对应主计划 §4.2、§4.4、§5.3–§5.5、§6.1–§6.4、§7.2、§7.11、§7.14、§8.0 Phase 1、§9.2–§9.3、§10.2–§10.3、§11、§12.2。
