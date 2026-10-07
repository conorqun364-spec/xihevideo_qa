# Phase 2 统一 ReAct 与因果门禁实施计划

> **Standalone implementation override:** 本阶段在 `E:\code\my\_code\xihevideo_causal_qa` 内实施；旧 XiheVideo/XiHeRAG 仓库保持只读。
>
> **For agentic workers:** 本阶段只能在 Phase 0 契约和 Phase 1 真实工具池门禁通过后实施。按任务执行 TDD；本阶段不复制一套“普通 Agent/因果 Agent”，而是在同一个 QueryEngine/AgentRuntime 中使用 `question_kind` 和代码门禁。

**Goal:** 把所有视频问答统一到一个可审计 ReAct 循环，并实现 localization-first、原始 Query + Retrieval Seed occurrence 扩展、动态候选验证、causal evidence、充分性检查和最终回答门禁。

**Architecture:** `XiheVideo AgentService → QueryEngine → IntentRouter → CausalPhaseController` 是唯一生产路径。`general`、`temporal_localization`、`cause`、`purpose`、`result`、`identity`、`counterfactual`、`hidden_intent` 共享同一运行时，只在计划、时间方向、证据要求和 final gate 上由代码决定。模型可以提出 `EmbeddingDecision`，但不能跳过定位、验证、coverage、revision、budget 或 sufficiency。

**Tech Stack:** Python QueryEngine、structured tool choice、CausalPhaseController、EmbeddingRetrievalService port、EventOccurrence repository、QueryTrace ledger、pytest。

## Global Constraints

**2026-10-07 implementation mapping:** The single executable engine is
`src/xihevideo_causal_qa/runtime/query_engine.py`; references below to
`query/QueryEngine.py` identify that same existing engine. Orchestration lives in
`query/workflow.py`, with the public frozen-rollout entry in `AgentService.run_query`.
The answer contract is `2.1.0`; archived Phase 0 `2.0.0` artifacts are unchanged.
Local verification and deployment limitations are recorded in `reports/` and
`.superpowers/sdd/batch6-report.md`. Production flags remain off until Phase 5 gates pass.

- 第一个有效外部工具调用必须属于 localization role；只有同一 frozen snapshot 下 fresh cached anchor 才能跳过重复定位，但仍必须重新验证。
- 初定位输出 `LocalizationObservation + RetrievalSeedSpan`；相似度只生成 `CandidateSpan`；确认事实必须经过 `verify_video_candidate`。
- `expand_similar_occurrences` 只在 `embedding_decision` 阶段执行，必须分别编码冻结原始 Query 和合格 Retrieval Seed；无合格 seed 时 handler 调用次数为 0。
- 验证开始后 embedding 分支永久关闭；无候选与动态合格候选全部未确认共享一次 query-only fallback 额度。
- `check_causal_sufficiency` 与 `before_final_answer` 是代码动作，不是模型可绕过的普通工具。
- 技术/覆盖失败不能转为“未发生”；未覆盖区间必须在 AnswerEnvelope 中披露。

## 前置依赖与非目标

**前置依赖：** Phase 0、Phase 1；生产启用还依赖 Phase 3C verified occurrence 和 Phase 3D ready index。主计划 §5.1–§5.7、§6.4、§7.2、§7.13、§9.2。

**非目标：** 不实现底层动作/任务模型、轻量扫描、PTS 映射、Milvus collection、Agent ledger 的底层持久化；这些由 Phase 3、4A 负责。

**Migration ownership:** Phase 2 独占 `src\xihevideo_causal_qa\migrations\0007_causal_query.sql`，用于 query snapshot、overlay、anchor、causal packet 和 sufficiency decision；不得修改既有 migration 或其他阶段 repository。

## 文件责任地图

| 责任 | Create | Modify | Test |
|---|---|---|---|
| Query snapshot/intent | `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\query\query_snapshot.py` | `src\xihevideo_causal_qa\query\intent_router.py`、`modelClient.py` | `tests\causal\test_intent_and_snapshot.py` |
| Phase controller | `src\xihevideo_causal_qa\query\causal\phase_controller.py` | `src\xihevideo_causal_qa\query\causal\contracts.py` | `tests\causal\test_phase_controller.py` |
| Localization/rank | `src\xihevideo_causal_qa\query\causal\localization.py`、`candidate_ranking.py` | `QueryEngine.py` | `tests\causal\test_localization_first.py`、`test_candidate_ranking.py` |
| Embedding decision/expansion | `src\xihevideo_causal_qa\query\causal\embedding_decision.py`、`embedding_expansion.py` | `src\xihevideo_causal_qa\tools\causal\embedding_facade.py` | `tests\retrieval\test_query_seed_expansion.py` |
| Verify/fallback/boundary | `src\xihevideo_causal_qa\query\causal\candidate_verifier.py`、`boundary_refiner.py`、`fallback.py` | `QueryEngine.py` | `tests\causal\test_verification_fallback.py` |
| Temporal/evidence/final | `src\xihevideo_causal_qa\query\causal\temporal_plan.py`、`answer_renderer.py` | `src\xihevideo_causal_qa\query\causal\phase_controller.py` | `tests\causal\test_temporal_sufficiency.py`、`test_answer_gate.py` |
| Trace/replay handoff | 无新权威对象 | `src\xihevideo_causal_qa\runtime\trace_contracts.py` | `tests\causal\test_react_trace.py` |

## Interfaces

```text
run_query(request: QueryRequest, context: TrustedQueryContext) -> AnswerEnvelope
plan_intent(snapshot: QuerySnapshot) -> IntentPlan
observe_phase(phase: CausalPhase, action: ToolAction, result: ToolResult) -> PhaseDecision
rank_localization(observations: list[LocalizationObservation]) -> QualifiedCandidateSet
decide_embedding(snapshot, candidates) -> EmbeddingDecision
expand_similar_occurrences(snapshot, seeds, policy) -> CandidateSearchResult
verify_candidates(candidates, limit) -> list[VerificationAggregate]
build_temporal_plan(question_kind, selected_anchor) -> TemporalSearchPlan
check_sufficiency(packet, context) -> SufficiencyDecision
before_final_answer(decision, envelope) -> FinalGateDecision
```

## 强制状态机

```text
intent_ready
→ localization_planning
→ anchor_localize
→ anchor_rank
→ embedding_decision
→ [expand_similar_occurrences]
→ anchor_confirm
→ [query_only_fallback → anchor_confirm]
→ selected_anchor
→ [boundary_refine]
→ temporal_expand
→ evidence_assemble
→ sufficiency_decision
→ [media_context → media_analyze → sufficiency_decision_once]
→ answer_compose | unresolved
```

`general` 也经过同一 ReAct runtime，但可以在 `intent_ready` 后走现有非因果证据计划；它不能让 causal 工具泄漏到普通请求，也不能改变统一 trace envelope。

## 实施任务

### Task 2.1：冻结 QuerySnapshot 和 question_kind 路由

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\query\query_snapshot.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\query\intent_router.py`、`modelClient.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\causal\test_intent_and_snapshot.py`

**Interfaces:**

```text
build_query_snapshot(request, policy) -> QuerySnapshot
classify_question_kind(snapshot) -> QuestionKind
```

- [ ] Step 1: 写 `cause/result/purpose/identity/counterfactual/hidden_intent/temporal_localization/general` 的同义表达参数化测试。
- [ ] Step 2: 测试 snapshot 冻结原始文本、digest、tenant/video/revision/timeline/index generation 和 policy；模型 rewrite 只能作为附加 variant。
- [ ] Step 3: 实现确定性路由优先级和不确定时的安全降级（`general` 或 unresolved，按配置）。
- [ ] Step 4: 验证进行中的 query 不因后台新 revision 或 feature flag 改变 snapshot。
- [ ] Step 5: 运行 `pytest tests/causal/test_intent_and_snapshot.py -q`。

失败/降级/回滚：无法建立可信 scope 或 question_kind 时拒绝 causal path；不把模糊意图直接标成 cause，也不自动增加搜索预算。

### Task 2.2：实现 localization-first 与动态合格候选排序

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\query\causal\localization.py`、`candidate_ranking.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\query\QueryEngine.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\causal\test_localization_first.py`、`test_candidate_ranking.py`

**Interfaces:**

```text
localize_anchor(snapshot, tool_pool) -> list[LocalizationObservation]
rank_localization(observations, policy) -> QualifiedCandidateSet
```

- [ ] Step 1: 写测试断言第一个有效外部工具属于 localization；embedding-before-localization 的 handler 次数为 0。
- [ ] Step 2: 实现动作/任务/对象/OCR/ASR/声音最小必要工具计划，允许独立只读 locator 并行，但 reducer 保序。
- [ ] Step 3: 实现来源校验、coverage、RRF/NMS、主体兼容性和稳定 tie-break；固定 Top-K 不作为语义合格条件。
- [ ] Step 4: 测试无候选、partial locator、主体歧义、重复窗口和缓存 anchor 重新验证。
- [ ] Step 5: 把 `qualified_count/coverage/gap_ranges` 写入 trace。

失败/降级/回滚：无候选进入共享 fallback 额度；locator 技术失败产生 `localization_unavailable` 或 gap，不能直接回答不存在。

### Task 2.3：实现 EmbeddingDecision 与原始 Query + Retrieval Seed 双路扩展

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\query\causal\embedding_decision.py`、`embedding_expansion.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\tools\causal\embedding_facade.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\retrieval\test_query_seed_expansion.py`

**Interfaces:**

```text
decide_embedding(snapshot, candidate_set, model_proposal) -> EmbeddingDecision
expand_candidates(snapshot, decision, qualified_seeds) -> CandidateSearchResult
```

- [ ] Step 1: 写 skip/use/forced/unavailable 四类决策测试；没有合格 seed 时断言 `expand_similar_occurrences` handler 为 0。
- [ ] Step 2: 实现服务端从 `snapshot.original_user_query_text` 注入 Query，模型只能提交 policy proposal 和 seed ids。
- [ ] Step 3: 调用 QueryEncoder 与 SeedEncoder 分别召回；保存 query/seed raw score、calibrated score、rank、branch best、dynamic threshold。
- [ ] Step 4: 实现 `dynamic_threshold=max(absolute_score_floor,best_score*relative_score_ratio)`、probe 扩展、qualified-but-not-scheduled、时间聚类和 root evidence folding。
- [ ] Step 5: 验证 seed branch timeout/error 不删除 query branch，seed vote 有 cap 且不影响 evidence family vote/confirmed/causal level。

失败/降级/回滚：契约/模型/generation 不兼容时分支失败关闭；Milvus 不可用时保留 locator seed 验证或返回 unresolved，禁止把未扩展解释为没有 occurrence。

### Task 2.4：实现 PhaseController 和阶段结果字段门禁

**Files:**

- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\query\causal\phase_controller.py`
- Modify: `src\xihevideo_causal_qa\query\causal\contracts.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\causal\test_phase_controller.py`

**Interfaces:**

```text
transition(current_phase, action, observation) -> PhaseDecision
allowed_actions(phase, context) -> tuple[ToolRef, ...]
```

- [ ] Step 1: 为每条合法主干和非法跳转写状态机测试，特别是 `anchor_confirm → expand`、模型直接 final、验证后重复扩展。
- [ ] Step 2: 实现显式 `embedding_decision` 阶段；进入 `anchor_confirm` 后关闭扩展分支并记录 effective policy。
- [ ] Step 3: 对每个 tool result 执行 required-field、scope、coverage、revision 和 source-ref 检查。
- [ ] Step 4: 使 `check_causal_sufficiency` 和 `before_final_answer` 只能由 controller 触发。
- [ ] Step 5: 测试重试、重复 tool call、stale result、orphan result 和取消状态的拒绝。

失败/降级/回滚：非法转移返回 `phase_transition_rejected` 并终止当前 causal path；不把模型的自然语言“已完成”当作阶段完成。

### Task 2.5：实现动态候选验证、唯一 fallback 和边界修正

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\query\causal\candidate_verifier.py`、`fallback.py`、`boundary_refiner.py`
- Modify: `src\xihevideo_causal_qa\query\QueryEngine.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\causal\test_verification_fallback.py`

**Interfaces:**

```text
verify_candidates(qualified_candidates, limit) -> VerificationRun
run_query_only_fallback(snapshot, budget) -> QualifiedCandidateSet
refine_boundary(selected_anchor, request) -> BoundaryRefinementResult
```

- [ ] Step 1: 写第一名失败、第二名成功、全部失败、fallback 共享一次、超过 verify cap 的测试。
- [ ] Step 2: 实现只验证动态合格候选；不得为凑 K 引入阈值外结果。
- [ ] Step 3: 实现无候选/全部未确认共用 `query_only_fallback_used`，fallback 不重置总验证次数。
- [ ] Step 4: 实现 verifier/refiner 互斥字段白名单和整批回退；边界失败保留 coarse confirmed。
- [ ] Step 5: 测试 temporal localization 的多 occurrence 返回、因果多 anchor 歧义和 disambiguation。

失败/降级/回滚：fallback 仍失败返回 `unresolved/localization_unavailable`；不能全视频 VLM 扫描或把排名第一直接当事实。

### Task 2.6：实现按 question_kind 的时间检索和 causal packet

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\query\causal\temporal_plan.py`
- Modify: `src\xihevideo_causal_qa\tools\causal\evidence_facade.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\causal\test_temporal_sufficiency.py`

**Interfaces:**

```text
build_temporal_plan(question_kind, anchor) -> TemporalSearchPlan
retrieve_evidence(plan, tool_pool) -> CausalEvidencePacket
```

固定搜索顺序：`cause=before→target→after`、`purpose=target→after→before`、`result=after→target→before`、`identity=target→after→before`、`counterfactual=target→before→after`、`hidden_intent=target→before→after`；`temporal_localization` 只检索 target，`general` 不进入 causal packet。

- [ ] Step 1: 为每个 question_kind 写顺序和禁止倒置的测试。
- [ ] Step 2: 实现逐方向原子区间、gap、modality coverage、扩展轮次和停止原因记录。
- [ ] Step 3: 组装 `CausalEvidencePacket` 的 target occurrence、candidate causes、temporal edges、mechanism evidence、audio_visual_alignment、alternatives、missing evidence。
- [ ] Step 4: 测试 `searched_complete`、partial、not_indexed、provider_unavailable、budget_exhausted 的否定语义。
- [ ] Step 5: 验证 hidden_intent 永远不允许 media injection。

失败/降级/回滚：任何方向存在 gap 时只能 answered_with_limitations 或 unresolved；后续结果不能被标成 cause。

### Task 2.7：实现 sufficiency、claim audit 和 AnswerEnvelope

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\query\causal\answer_renderer.py`
- Modify: `src\xihevideo_causal_qa\query\causal\phase_controller.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\causal\test_answer_gate.py`

**Interfaces:**

```text
check_sufficiency(packet, context) -> SufficiencyDecision
before_final_answer(decision, claims) -> FinalGateDecision
render_answer(decision, selected_anchor, packet) -> AnswerEnvelope
```

- [ ] Step 1: 写缺 selected anchor、缺 before/target/after、关键字段冲突、stale occurrence、coarse boundary 的失败测试。
- [ ] Step 2: 实现 code-owned minimum evidence set、claim-to-evidence audit 和 causal level/措辞匹配。
- [ ] Step 3: 实现 `answered/answered_with_limitations/unresolved`、`reported/observed_mechanism/inferred_explanation` 和全局 PTS 引用。
- [ ] Step 4: 验证 renderer 只能读取 confirmed fresh `EventOccurrence` 和通过的 `SufficiencyDecision`，不能读取 raw CandidateSpan 作为答案。
- [ ] Step 5: 测试 final gate 拒绝模型直接调用 `final_answer`、拒绝因果证据不足和引用断链。

失败/降级/回滚：门禁失败返回结构化 unresolved；粗边界使用“约在”，不伪造毫秒精度；旧非因果路径保持原协议。

### Task 2.8：端到端 ReAct 轨迹、回放和 feature flag

**Files:**

- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\query\QueryEngine.py`
- Modify: `src\xihevideo_causal_qa\runtime\trace_contracts.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\causal\test_react_trace.py`、`tests\causal\test_feature_flag_regression.py`

**Interfaces:**

```text
run_query(...) -> AnswerEnvelope
replay_query_trace(trace_id, mode="read_only") -> ReplayResult
```

- [ ] Step 1: 用“车辆突然停车” fixture 验证 `locate → expand(Query+Seed) → verify → causal evidence → sufficiency → answer` 轨迹。
- [ ] Step 2: 验证 skip embedding、第一候选错第二候选成功、fallback 一次、缓存 anchor 强制 verify、provider failure 和 unresolved。
- [ ] Step 3: replay 不调用 provider；reexecute 必须产生新 run_id。
- [ ] Step 4: 关闭 `progressive_causal_qa_enabled` 时 general/旧 non-causal QA 行为不变，关闭 embedding flag 不绕过验证。
- [ ] Step 5: 运行 Phase 2 全集并归档 trace digest、handler call counts、coverage 和 AnswerEnvelope。

失败/降级/回滚：生产 flag 在 3C/3D 未 ready 时保持关闭；运行中 query 不切换 snapshot；异常只回到旧非因果路径或 unresolved，不回到无门禁 causal answer。

## 阶段退出门禁

- [ ] 所有 question_kind 共享同一 ReAct 主循环，没有第二套 causal Agent。
- [ ] 第一个有效外部调用 localization；无合格 seed 时 expansion handler 为 0。
- [ ] Query 和 Seed 分别编码、召回、校准、排名；动态候选和 probe 截断可回放。
- [ ] 验证只消费动态合格候选；fallback 只有一次且不重置总预算。
- [ ] verifier/refiner 字段边界、按 question_kind 搜索顺序、coverage gap 和否定语义全部通过测试。
- [ ] sufficiency 和 final gate 由代码执行；raw similarity、未验证 observation、技术失败均不能生成答案。
- [ ] 标准五步轨迹、所有分支轨迹、feature flag 回归和 replay 测试报告已归档。

## 主计划对应关系

对应主计划 §4.1、§4.3、§5.1–§5.7、§6.4、§7.2、§7.11、§7.13–§7.14、§7.17、§8.0 Phase 2、§9.2、§9.6–§9.7、§10.2–§10.3、§11、§12.2。
