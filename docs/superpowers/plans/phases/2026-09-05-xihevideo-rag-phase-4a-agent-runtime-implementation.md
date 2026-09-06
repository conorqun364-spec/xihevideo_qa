# Phase 4A 企业级 Agent Runtime 实施计划

> **Standalone implementation override:** 本阶段在 `E:\code\my\_code\xihevideo_causal_qa` 的隔离 worktree 中实施；旧 XiheVideo/XiHeRAG 仓库保持只读。
>
> **For agentic workers:** 本阶段把 XiheVideo AgentService/QueryEngine 的生命周期契约实现为可持久化、可回放、可取消的 runtime；不迁移 XiHeRAG 或 Claude Code 的 Agent/答案循环。每个任务必须先写失败测试再实现。

**Goal:** 建立企业级 Agent Runtime 基础：版本化 AgentDefinition、显式 loop、append-only action ledger、Observation artifact/projection、预算/deadline、父子取消、Supervisor 和确定性 replay。

**Architecture:** 保留 `AgentService + QueryEngine` 作为入口，把运行控制、工具生命周期和审计职责下沉到 `src/xihevideo_causal_qa/runtime/`。主 Agent 可以调用 causal facade，但只有 QueryEngine/CausalPhaseController 能发布答案；子 Agent 只能返回 Observation/EvidenceProposal，不能修改 revision、sufficiency 或 active index。

**Tech Stack:** Python async/task orchestration、现有 cancellation token、PostgreSQL ledger/transcript、对象存储大结果、pytest、clock/UUID injection、OpenTelemetry-compatible trace IDs。

## Global Constraints

- 每个 run、phase、tool call、attempt、provider call 都有唯一 ID 和终态；早期拒绝也必须落 ledger。
- replay 默认只读已持久化 snapshot/Observation，不调用 provider；显式 reexecute 创建新 `run_id`。
- 取消状态必须经过 `cancel_requested → cancelling → cancelled`，资源释放完成前不能报告完成。
- 并发只由 resource class、phase dependency 和 cancellation tree 决定；共享 context reducer 串行提交。
- ledger append-only；修正通过新 revision/event，不原地覆盖历史事实。
- Phase 4A must not modify `runtime\errors.py`; runtime、replay、resource-release 错误码由已评审 Phase 0 基线提供。
- Phase 4A imports `ArtifactRef/ArtifactLease/ArtifactStorePort/CleanupReport` from `storage\artifact_contracts.py` and does not own artifact byte deletion or GC.

## 前置依赖与非目标

**前置依赖：** Phase 0；Phase 1/2 的 tool/phase contract 使用 fixture/port 并行接入，真实跨阶段集成在合并后执行。主计划 §4、§7.5、§7.17、§9.5。

**非目标：** 不实现跨视频调度、媒体预处理、向量索引、causal 工具内部模型；4B 和 3A–3D 负责这些能力。

**Migration ownership:** Phase 4A 独占 `src\xihevideo_causal_qa\migrations\0003_agent_runtime.sql`。本阶段使用 `runtime\repository.py`，不得修改 Phase 3A 的 `storage\media_repository.py`、`0002_media_timeline.sql` 或稳定 migration runner。

`0003_agent_runtime.sql` must be independently applicable immediately after
`0001_contract_baseline.sql` and must not reference tables owned by `0002_media_timeline.sql`.
Media and artifact linkage is stored as immutable scalar IDs plus scope/digest
fields; any cross-domain foreign key is deferred to a later integration migration.

## 文件责任地图

| 责任 | Create | Modify | Test |
|---|---|---|---|
| AgentDefinition | `src\xihevideo_causal_qa\runtime\definitions.py` | 无 | `tests\runtime\test_agent_definition.py` |
| Run/ledger | `src\xihevideo_causal_qa\runtime\run.py`、`ledger.py`、`attempts.py`、`repository.py`、`migrations\0003_agent_runtime.sql` | 无 | `tests\runtime\test_ledger_lifecycle.py`、`test_runtime_migration.py` |
| Tool executor | `src\xihevideo_causal_qa\runtime\tool_executor.py` | 无 | `tests\runtime\test_tool_attempt_lifecycle.py` |
| Transcript/artifact | `src\xihevideo_causal_qa\runtime\transcript.py`、`artifacts.py` | 无 | `tests\runtime\test_replay_projection.py` |
| Cancellation/budget | `src\xihevideo_causal_qa\runtime\cancellation.py`、`budget.py` | 无 | `tests\runtime\test_cancel_budget.py` |
| Supervisor/telemetry | `src\xihevideo_causal_qa\runtime\supervisor.py`、`telemetry.py` | 无 | `tests\runtime\test_supervisor_recovery.py`、`test_replay_determinism.py` |

## Interfaces

```text
start_agent_run(request: RunRequestDraft, definition, policy) -> AgentRun
reserve_run_identity(request_id) -> RunIdentity
append_action(run_id, action) -> LedgerEntry
begin_tool_call(run_id, spec, input_digest) -> ToolCallHandle
finish_tool_call(handle, outcome) -> ToolCallTerminal
request_cancel(run_id, reason) -> CancellationState
replay_run(run_id, mode="read_only") -> ReplayResult
reexecute_run(run_id, overrides) -> AgentRun
supervisor_reconcile(now) -> list[RecoveryAction]
```

`RunRequestDraft` contains the validated `QueryRequest` inputs except `run_id`.
`start_agent_run` reserves one identity, constructs the canonical `QueryRequest`
with that ID, calls Phase 0 `build_query_snapshot`, and only then persists
`AgentRun`. It never accepts a prebuilt snapshot alongside an unbound request.

创建顺序固定为 `reserve_run_identity → QueryRequest → QuerySnapshot → AgentRun`。`run_id` 在构建 snapshot 前预留，AgentRun 必须复用该 ID；reexecute 预留新 ID 并重建 snapshot，禁止反向修改旧 snapshot。

`runtime\tool_executor.py` 只拥有 Phase 4A runtime lifecycle：pending/running/terminal ledger、attempt、timeout、retry、deadline、cancellation 和 lease。每次 attempt 通过 `FacadeInvoker` port 调用 Phase 1 单次 facade executor，不复制 alias/schema/provider 适配逻辑。

## 实施任务

### Task 4A.1：版本化 AgentDefinition 与 scope/权限

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\runtime\definitions.py`
- Test: `tests\runtime\test_agent_definition.py`

**Interfaces:**

```text
resolve_agent_definition(name, version, context) -> AgentDefinition
validate_child_definition(parent, child) -> DefinitionDecision
```

- [ ] Step 1: 测试缺 name/version/hash、`tools=None`、未知 tool、超出 phase/scope、子 Agent 发布答案的定义均失败。
- [ ] Step 2: 实现 definition hash、allowed roles、resource budget、max depth、output kind（Observation/EvidenceProposal）。
- [ ] Step 3: 保留 XiheVideo AgentService 的兼容入口，把旧定义转成显式版本；不引入第二个 Agent runtime。
- [ ] Step 4: 测试子 Agent 不能写 revision、active index、confirmed 或 AnswerEnvelope。
- [ ] Step 5: 运行定义快照和兼容矩阵。

失败/降级/回滚：定义解析失败关闭当前子任务；不静默跳过无效定义或放宽 `tools=['*']`。

### Task 4A.2：实现 AgentRun、append-only ledger 和 tool attempt 生命周期

**Files:**

- Create: `src\xihevideo_causal_qa\runtime\run.py`、`ledger.py`、`attempts.py`
- Create: `src\xihevideo_causal_qa\runtime\repository.py`
- Create: `src\xihevideo_causal_qa\migrations\0003_agent_runtime.sql`
- Test: `tests\runtime\test_ledger_lifecycle.py`、`test_tool_attempt_lifecycle.py`
- Test: `tests\runtime\test_runtime_migration.py`

**Interfaces:**

```text
reserve_run_identity(request_id) -> RunIdentity
create_run(snapshot, definition, reserved_identity) -> AgentRun
append_ledger(entry) -> LedgerEntry
begin_attempt(tool_call) -> ToolAttempt
finish_attempt(attempt_id, terminal) -> ToolAttempt
```

- [ ] Step 1: 写 run identity 预留、snapshot/run ID 一致性，以及 pending/running/succeeded/failed_retryable/failed_terminal/cancelled/orphaned 生命周期测试。
- [ ] Step 2: 实现早期 permission/phase/schema 拒绝也先写 pending，再在 finally 写唯一终态。
- [ ] Step 3: 用 input/output digest、schema version、budget before/after、retry_count、lease_id 形成 append-only entry。
- [ ] Step 4: 测试重复 finish、并发 finish、进程崩溃后 orphan attempt 和幂等重试。
- [ ] Step 5: 验证 ledger 事件可按 run→phase→tool→provider→resource 反向检索。

失败/降级/回滚：重复终态写入拒绝；进程崩溃由 supervisor 标记 orphaned，不把 orphan 当成功；历史 ledger 不删除。

### Task 4A.3：持久化 transcript、Observation artifact 和模型投影

**Files:**

- Create: `src\xihevideo_causal_qa\runtime\transcript.py`、`artifacts.py`
- Test: `tests\runtime\test_replay_projection.py`

**Interfaces:**

```text
append_decision(trace_id, decision) -> TranscriptEntry
store_observation(observation, artifact_store: ArtifactStorePort) -> ArtifactRef
project_for_model(artifact_ref, projection_version, budget) -> ModelObservation
```

- [ ] Step 1: 测试完整多模态 payload 不进入 transcript，只保存 Phase 0 ArtifactRef、digest、lease 和 provenance。
- [ ] Step 2: 实现有界投影、schema/projection version、分页和脱敏；通过 injected ArtifactStorePort 读写，不实现对象删除或 GC。
- [ ] Step 3: 确保压缩保留未完成 phase、snapshot、tool refs、coverage gap 和错误码。
- [ ] Step 4: 测试大结果、分页顺序、投影版本不兼容、artifact 缺失和脱敏失败。
- [ ] Step 5: 验证 projection 只影响模型可见视图，不改变 canonical evidence。

失败/降级/回滚：artifact 读取失败返回 `projection_pending` 或 unresolved；不能用 summary 伪造完整证据；Phase 4A 只释放 lease 并记录 retention reference，byte deletion/GC 由 Phase 3A owner 执行。

### Task 4A.4：实现预算、deadline、取消树和 provider abort

**Files:**

- Create: `src\xihevideo_causal_qa\runtime\budget.py`、`cancellation.py`
- Test: `tests\runtime\test_cancel_budget.py`

**Interfaces:**

```text
make_child_token(parent, deadline, budget) -> CancellationToken
request_cancel(run_id, reason) -> CancellationState
release_resources(token) -> CleanupReport
```

- [ ] Step 1: 测试 batch→video→shard→stage→tool 的取消传播、超时、预算耗尽和子 token 独立终态。
- [ ] Step 2: 实现 `cancel_requested→cancelling→cancelled`；接入 FFmpeg/GPU/provider abort adapter 和 cleanup finalizer。
- [ ] Step 3: 测试取消期间新 tool call 被拒绝，已运行调用完成清理后才结束。
- [ ] Step 4: 验证重试不会重置原始 deadline 或静默增加预算。
- [ ] Step 5: 记录释放时延、未释放 lease 和失败原因。

失败/降级/回滚：provider 不支持 abort 时执行 bounded drain + cleanup，状态保持 cancelling 直到资源确认释放；不把 Python future cancel 当作资源已释放。

### Task 4A.5：实现确定性 replay、reexecute 和 supervisor 恢复

**Files:**

- Create: `src\xihevideo_causal_qa\runtime\supervisor.py`、`telemetry.py`
- Test: `tests\runtime\test_supervisor_recovery.py`、`test_replay_determinism.py`

**Interfaces:**

```text
replay_run(run_id, mode="read_only") -> ReplayResult
reexecute_run(run_id, overrides=None) -> AgentRun
supervisor_reconcile(now) -> list[RecoveryAction]
```

- [ ] Step 1: 测试 replay 不调用 provider，使用冻结 snapshot 和持久化 Observation 重建 phase/decision/output。
- [ ] Step 2: 测试同一输入 ledger digest、trace digest、AnswerEnvelope 结构一致。
- [ ] Step 3: 实现 reexecute 新 run_id、新 attempt、显式原因和 lineage，不覆盖旧 trace。
- [ ] Step 4: supervisor 检测 stale heartbeat、orphan tool call、超时 lease、半成品 artifact 并执行安全恢复。
- [ ] Step 5: 测试恢复后幂等重试、重复发布保护和旧 run 只读。

失败/降级/回滚：replay 缺 artifact 时返回可定位的 `replay_incomplete`；reexecute provider failure 不改变旧 run 状态；supervisor 无法确认 lease 时保持保护性锁定。

### Task 4A.6：接入 QueryEngine 并完成 runtime 安全回归

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\runtime\query_engine.py`
- Create: `src\xihevideo_causal_qa\services\agent_service.py`
- Test: `tests\runtime\test_queryengine_runtime_integration.py`、`test_runtime_security.py`

**Interfaces:**

```text
AgentService.start_run(...) -> AgentRun
QueryEngine.execute_step(...) -> LedgerEntry + ModelObservation
```

- [ ] Step 1: 测试 QueryEngine 每个外部调用均有 tool call/attempt/terminal ledger。
- [ ] Step 2: 验证 causal controller 的 phase gate、sufficiency gate 和 answer authority 不被 runtime shortcut 绕过。
- [ ] Step 3: 测试重入、租户 scope 泄漏、trace id 冲突、模型投影越权和敏感 artifact 脱敏。
- [ ] Step 4: 运行 Phase 1/2 contract suite 与 runtime suite。
- [ ] Step 5: 生成 run/replay/cancel/budget 指标快照。

失败/降级/回滚：runtime 接入失败时 feature flag 保持关闭，旧 AgentService 继续服务；不得在半接入状态下启用新 causal path。

**Branch migration gate:** 分支只运行 Phase 0 + runtime fixtures，并在一次性空库上按 `0001,0003` 应用、重复应用和 checksum mismatch 测试；数据库不能保留或升级。Phase 1/2 真实 registry/controller 集成不属于此门禁。

**Post-merge migration gate:** 合并 Phase 3A 后，从空库按 `0001,0002,0003` 完整重跑，再执行真实 registry/controller 与 media/artifact integration；不得用分支数据库替代该门禁。

## 阶段退出门禁

- [ ] 每个 run/tool attempt 有唯一、可审计、不可重复的终态；orphan 不算成功。
- [ ] replay 不调用 provider，reexecute 创建新 run，结果和 digest 可重建。
- [ ] 取消传播到子任务和 provider，资源释放确认后才标记 cancelled。
- [ ] 子 Agent 只能输出 Observation/EvidenceProposal，不能发布答案、修改 revision 或降低 sufficiency。
- [ ] 预算、deadline、权限、scope、投影和 artifact lineage 有自动化安全测试。
- [ ] QueryEngine 接入不绕过 Phase 2 controller；运行时指标和恢复报告归档。
- [ ] Git diff 只新增 `0003_agent_runtime.sql`，未修改 `0001`、`0002`、media repository 或 migration runner。
- [ ] Git diff 未修改 `runtime/errors.py`、`storage/artifact_contracts.py`、`storage/object_store.py` 或 `storage/artifact_gc.py`。

## 主计划对应关系

对应主计划 §4.1–§4.8、§7.5、§7.17、§8.0 Phase 4、§9.5、§10.2–§10.3、§11、§12.2。
