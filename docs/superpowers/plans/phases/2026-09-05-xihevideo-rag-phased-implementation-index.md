# xihevideo_causal_qa 分阶段实施计划索引

> **Standalone implementation override:** 本仓库是获准实施的独立工程。原文中“只规划、不修改业务源码”的限制仅描述历史文档轮次，不限制本次用户已明确授权的实现。
>
> **For agentic workers:** 实施任何阶段前，必须使用 `subagent-driven-development` 或 `executing-plans`，逐任务执行 TDD、评审和验证。

**Goal:** 在独立项目 `E:\code\my\_code\xihevideo_causal_qa` 中实现本仓库保存的主权威方案 `docs\superpowers\plans\2026-08-08-xihevideo-rag-causal-qa-final-architecture-plan.md`，并按阶段独立评审、测试和交付。

**Architecture:** 保留主计划的 Phase 0–5 总体编号；把原本过大的 Phase 3 拆为 3A–3D，把原 Phase 4 拆为 4A–4B。XiheVideo `AgentService + QueryEngine`、统一 ReAct、Milvus 生产向量权威、PostgreSQL 元数据权威和对象存储媒体权威不变。阶段文档只细化实现任务，不复制或改写主架构。

**Tech Stack:** Python 3.11、独立 `src/xihevideo_causal_qa` 包、FFmpeg/ffprobe、PostgreSQL 契约、SQLite 测试适配器、Milvus port、对象存储 port、pytest、结构化 QueryTrace。

## Global Constraints

- `E:\code\my_code\XiheVideo` 与 `E:\code\my_code\XiHeRAG` 仅作只读参考；所有实现、测试、文档和 migration 只写入本仓库。
- 包路径统一为 `src\xihevideo_causal_qa\...`；测试路径统一为 `tests\...`。
- migration 所有权以 `..\2026-09-05-xihevideo-causal-qa-migration-ownership.md` 为准；阶段不得共同修改单体 migration 注册表。
- Batch 2 共享接口与非 SQL 所有权以 `..\2026-09-05-xihevideo-causal-qa-batch2-interface-ownership.md` 为准；三个并行阶段不得自行重定义共享类型。
- XiheVideo 是唯一生产 Agent 和答案出口；XiHeRAG 只以 provider/port/strategy/adapter 接入。
- 生产实际浮点向量只保存于 Milvus；PostgreSQL 保存 `EmbeddingRecord`、manifest、revision、状态和血缘；对象存储保存媒体和证据文件。
- 因果与动作查询必须 localization-first；工具初定位后，`expand_similar_occurrences` 才能使用冻结的原始 Query + 合格 Retrieval Seed 分别召回。
- embedding 只能生成候选，不能生成 confirmed、causal edge 或最终答案。
- 轻量扫描运动峰值使用视频内 P95/robust-z；不得复用正式抽帧 `change_threshold`。
- 所有阶段必须记录失败、降级、重试、取消和回滚语义；技术失败不能转换为“事件不存在”。
- 阶段文档中的 Create/Modify 是本仓库的实际实施边界。

## 阶段总览

| 阶段 | 实施文档 | 可交付边界 | 主要依赖 |
|---|---|---|---|
| 0 | [Phase 0 契约与基线](2026-09-05-xihevideo-rag-phase-0-contract-baseline-implementation.md) | 类型、状态、错误、存储和测试 fixture 冻结 | 无 |
| 1 | [Phase 1 Causal 工具池](2026-09-05-xihevideo-rag-phase-1-causal-tool-pool-implementation.md) | 真实 canonical facade、角色和能力过滤 | 0 |
| 2 | [Phase 2 统一 ReAct](2026-09-05-xihevideo-rag-phase-2-unified-react-causal-implementation.md) | 单一 ReAct、Query+Seed 扩展、验证和最终门禁 | 0、1；生产启用还依赖 3C、3D |
| 3A | [Phase 3A 媒体时间轴](2026-09-05-xihevideo-rag-phase-3a-media-timeline-implementation.md) | revision、存储引用、PTS 映射 | 0 |
| 3B | [Phase 3B 预处理与抽帧](2026-09-05-xihevideo-rag-phase-3b-preprocessing-frame-implementation.md) | 轻扫、运动峰值、智能切分、动态抽帧 | 0、3A |
| 3C | [Phase 3C 证据与 occurrence](2026-09-05-xihevideo-rag-phase-3c-occurrence-implementation.md) | 多模态证据、ActionObservation、EventOccurrence | 0、3A、3B |
| 3D | [Phase 3D 向量与索引](2026-09-05-xihevideo-rag-phase-3d-vector-index-implementation.md) | EmbeddingRecord、Milvus、manifest、Query+Seed 检索 port | 0、3A、3C |
| 4A | [Phase 4A Agent Runtime](2026-09-05-xihevideo-rag-phase-4a-agent-runtime-implementation.md) | ledger、replay、取消、预算、supervisor | 0 |
| 4B | [Phase 4B 多视频调度](2026-09-05-xihevideo-rag-phase-4b-multivideo-scheduler-implementation.md) | 多视频并发、资源池、公平性、checkpoint/resume | 3A、3B、4A |
| 5 | [Phase 5 联调与发布](2026-09-05-xihevideo-rag-phase-5-rollout-implementation.md) | 双写、影子流量、灰度、回滚、最终 DoD | 2、3D、4A、4B |

## 当前实施状态（2026-10-07）

- Batch 3 / Phase 3B 已完成：一次轻量扫描、运动峰值、智能切分、shard/window、动态抽帧策略和 checkpoint/readiness 均已落地，归属 `0004_preprocessing.sql`。
- Batch 4 / Phase 3C 已完成：证据与 observation 投影、去重、版本化聚类、`EventOccurrence`/`CanonicalEvent` 及 coverage-aware absence 语义均已落地，归属 `0005_occurrences.sql`。
- Phase 3C 到 Phase 2 的 occurrence handoff 通过 `events.query_occurrence_adapter` 完成；只有 root-issued authority 签发的 `confirmed + fresh` 查询层 occurrence 可进入 Phase 2。
- Batch 5 / Phase 3D：已实现 Milvus SDK、scoped ANN、Query/Seed 独立检索、manifest、generation CAS 和历史回滚；新增 `0006_vector_index.sql`。
- Batch 6 / Phase 2：已接入现有 `runtime.query_engine.QueryEngine` 和 `AgentService.run_query`，包括验证、唯一 fallback、边界、方向证据、sufficiency、答案门禁和回放；新增 `0007_causal_query.sql`。
- Batch 7 / Phase 4B：已实现有界并发、租户公平、背压、lease fencing、取消回收、checkpoint/retry 和发布门禁；新增 `0008_scheduler.sql`。
- Batch 8 / Phase 5：已实现双写/影子执行、冻结灰度开关、指标门禁、可审计回滚和发布签核校验；新增 `0009_rollout.sql`。生产发布仍被真实 PostgreSQL、媒体对象存储、部署演练和人工签核门禁阻止，不能以本地测试替代。
- Phase 0 的 `2.0.0` 基线保持不变；Phase 2 答案契约按显式增量升级为 `2.1.0`。
- 本批次执行边界见 `../2026-10-07-batches5-8-execution.md`；验证记录见仓库 `reports/` 和 `.superpowers/sdd/`。

## 依赖图

```text
                         ┌────────────── Phase 1 工具池 ───────────────┐
                         │                                             │
Phase 0 契约与基线 ──────┼────────────── Phase 2 统一 ReAct ────────────┼──┐
        │                │                                             │  │
        ├─ Phase 3A 媒体 revision/PTS ── Phase 3B 预处理/抽帧 ── Phase 3C 证据/occurrence ── Phase 3D 向量/索引 ──┤
        │                                                                                               │
        └──────────────────────── Phase 4A Runtime ─── Phase 4B 多视频调度 ────────────────────────────┤
                                                                                                        │
                                                                                                  Phase 5 发布
```

Phase 1、3A、4A 在 Phase 0 通过后可以并行。Phase 2 的控制器可先用契约 fixture 完成测试；在 3C 的 verified occurrence 和 3D 的 ready index 通过前，不得开启生产 causal flag。

## 跨阶段 handoff

| 上游交付 | 下游消费方式 | 不满足时的行为 |
|---|---|---|
| Phase 0 `contracts.py`、schema 版本、错误码 | 所有阶段只引用版本化类型 | 拒绝构建或标记 contract mismatch，不自行定义同名字段 |
| Phase 1 canonical registry | Phase 2 从真实 registry 组装工具池 | 缺 role 返回 `causal_capability_unavailable` |
| Phase 3A `OriginalVideoRevision`/PTS | 3B、3C、3D 使用 immutable revision 和 global PTS | stale/timeline mismatch，禁止混用 |
| Phase 3B `ScanManifest`/`FrameSelection` | 3C 消费帧和窗口，3D 消费 evidence | partial/coverage gap 保留，不能伪装 complete |
| Phase 3C verified `EventOccurrence` | Phase 2 anchor/causal evidence，3D indexer | 未 confirmed 的 observation 不能进入答案或 ready index |
| Phase 3D `base_index_revision` | Phase 2 `VideoEmbeddingSearchTool` | generation 不 ready 时保留 locator 路径或 unresolved |
| Phase 4A ledger/replay/cancellation | 4B 调度和 Phase 5 审计 | orphan、未释放 lease 或 replay 不一致阻止发布 |

## 每阶段统一实施节奏

每个阶段的任务文档都按以下顺序执行：

1. 建立失败测试和 fixture；
2. 实现最小契约/模块；
3. 运行单元测试和契约测试；
4. 接入上游 handoff 并运行集成测试；
5. 运行阶段专属故障、降级、取消和回滚场景；
6. 通过退出门禁后才允许下游阶段使用该阶段的生产 flag。

## 总体完成标准

- 每个阶段文档都有明确 `Files / Interfaces / Tests / Exit Gate`；
- 所有阶段文档的路径均指向本独立仓库，且旧参考仓库保持只读；
- 主计划 §9 的 18 项 occurrence 矩阵、ReAct、registry、预处理、并发、向量和 feature flag 验收均有阶段归属；
- 任何阶段失败都能保留上一可用 revision 或返回结构化 unresolved，不回退到无门禁回答。

## 与主计划的关系

主计划仍是唯一权威。若阶段文档与主计划冲突，以主计划为准，并在实施评审中修订阶段文档；不得通过阶段文档引入新的 Agent、答案循环、向量权威或 occurrence 聚合规则。
