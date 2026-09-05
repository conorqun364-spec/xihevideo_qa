# XiheVideo + XiHeRAG 合并与因果 ReAct Implementation Plan（方案冻结版）

> **For agentic workers:** 后续获准实施时，必须逐任务使用 `subagent-driven-development`（推荐）或 `executing-plans`，并遵守 TDD、阶段评审和完成前验证。本轮禁止执行这些源码任务。

> 本文是方案冻结版，不是本轮源码实施记录。本阶段只确认架构、职责、接口、任务顺序和验收标准，不修改 `E:\code\my_code\XiheVideo`、`E:\code\my_code\XiHeRAG` 的源代码。
>
> 最后更新：2026-09-05。
>
> 参考基线：
> - `E:\code\my_code\XiHeRAG` 的视频切分、抽帧、CurveStream 和向量存储实现；
> - `E:\code\my_code\XiheVideo` 的 `AgentService`、`QueryEngine`、工具注册和任务运行时；
> - `E:\code\my_code\XiheVideo\docs\superpowers\specs\2026-07-18-progressive-single-video-causal-qa-design.md`；
> - `C:\Users\hl\Documents\视频\docs\superpowers\specs\2026-07-18-multimodal-video-retrieval-causal-qa-design.md`；
> - `E:\code\新建文件夹 (2)\claude-code\src` 的企业级 Agent Runtime 设计思想。

**Goal:** 以 XiheVideo 为唯一主工程和答案权威，吸收 XiHeRAG 的预处理与向量能力，建立“切分前轻量扫描 → 智能切分 → 切分后正式抽帧 → 多模态索引 → 工具初定位 → 可选 embedding 扩展 → 候选验证 → 因果证据 → 最终门禁”的可审计企业级视频问答方案。

**Architecture:** XiheVideo 保留 `AgentService + QueryEngine` 主 Agent 形式；XiHeRAG 只以 provider/port/strategy 的形式贡献算法，不迁移其辅助 Agent 或回答循环。因果查询由代码持有的 `CausalPhaseController` 约束 ReAct 阶段，模型只能在当前阶段的工具视图中选择动作。

**Tech Stack:** Python、现有 XiheVideo Tool/Repository/Agent Runtime、FFmpeg/ffprobe、ASR/OCR/动作/对象/声音模型、PostgreSQL 元数据与版本状态、Milvus 浮点向量与 ANN 索引、对象存储证据文件、版本化稀疏索引、结构化事件与可重放 QueryTrace、Mermaid 架构图。

## Global Constraints

- XiheVideo 是唯一主 Agent、唯一权限边界、唯一最终答案出口。
- XiHeRAG 不作为运行时包依赖；只迁移经过协议封装的算法和数据结构。
- 因果问题不得在初定位、验证、因果证据或充分性检查完成前回答。
- `Embedding` 只能扩展候选；它是定位后的可选能力，不能证明事件真实发生，也不能证明因果关系。
- 所有处理任务冻结不可变 `ProcessingPolicySnapshot`，运行中修改全局配置只影响新任务。
- 本期生产抽帧入口只接受 `frame_sampling_method=fps_change|curvestream`；`xiherag` 不是算法名，`auto/hybrid` 不进入本期生产枚举，旧值只能由显式迁移层转换并留下审计记录。
- 正式抽帧不得重复执行切分前的全视频扫描；扫描结果必须可持久化、校验和复用。
- 多视频并发必须受 GPU/CPU/磁盘/租户配额约束；单视频失败不能阻塞其他视频。
- 技术失败、provider 不可用、未覆盖区间和预算耗尽不能被转换为“事件不存在”。
- 所有候选、证据、回答和工具轨迹必须绑定 `video_id`、`revision_id`、`timeline_version`、`index_generation` 和模型/策略版本。
- 生产存储职责固定为：PostgreSQL 保存 canonical evidence、`EmbeddingRecord`、索引清单、版本、状态和血缘；Milvus 保存实际浮点向量、ANN 索引和召回前置过滤字段；对象存储保存原始视频、片段、图片、音频和其他证据文件。
- PostgreSQL 禁止保存实际浮点向量数组；SQLite/LEANN 只能用于本地开发、单元测试或离线实验，不能成为生产 fallback。Milvus 不可用或 generation 未通过完整性校验时，向量索引发布失败关闭。
- 因果查询的第一个有效外部工具调用必须属于 `localization` 角色；唯一例外是同一冻结快照下存在仍需重新验证的 fresh cached anchor。
- 因果和动作查询在工具初定位后若执行 occurrence 扩展，必须使用 `QuerySnapshot` 冻结的原始用户 Query 与合格 `RetrievalSeedSpan` 分别编码、分别召回；rewrite 只能增加辅助通道，不能替代原始 Query。
- “模型自主判断”只允许通过结构化 `ToolPlan`、`EmbeddingDecision` 和 `MediaContextRequest` 表达；代码持有的策略门禁拥有最终决定权。
- “无候选”和“动态合格候选集全部未确认”共享一次 `query_only_fallback_used` 查询级额度，整个查询最多回退一次。
- 检索不得把固定 Top-K 当成语义合格条件；必须采用“有界预召回 + 分支内校准分数 + 相对最佳分动态阈值 + 绝对质量下限 + 验证数量上限”。`K_probe/K_cap` 只控制资源，不能强制凑满候选。
- `ProcessingShard` 只负责并发、重试、检查点和取消；它不是镜头、语义事件、动作 occurrence 或用户答案边界。
- 轻量扫描阶段的运动峰值必须使用视频内自适应分布阈值；不得复用正式 `fps_change` 抽帧的 `change_threshold`（例如 `18.0`）作为扫描阈值。
- Verifier 只能修改语义验证状态；BoundaryRefiner 只能修改时间边界。两类结果必须独立持久化，任何字段越权均失败关闭。
- 确定性 replay 只能读取冻结快照和已持久化 Observation，默认禁止重新调用 provider；显式重执行必须创建新的 `run_id`。
- `OriginalVideo` 是唯一、不可变的媒体与 PTS 时间轴权威；数据库只保存媒体引用、时间映射、版本和关系，不保存视频 BLOB。
- `EventOccurrence` 才是用户答案与因果推理单元；`scene`、`semantic_event` 和 `CanonicalEvent` 分别承担场景、语义与规范事件职责。
- `ActionObservation` 只是模型观察；只有经过全局时间映射、去重/聚类、事实验证和必要边界修正后，才能生成 `EventOccurrence`。
- 一个连续动作跨越任意数量的 shard 时必须聚合为一个 `EventOccurrence`；同类动作真实发生多次或由不同主体执行时必须保留多个 occurrence。
- 用户答案、`EventOccurrence`、`EvidenceSpan` 和因果关系一律使用原视频全局半开区间 `[start_ms, end_ms)`；不得返回分片局部时间替代事件时间。

---

## 1. 当前审计结论与本方案要修复的差距

### 1.1 已存在的基础能力

XiHeRAG 已提供可复用的：

- 固定切分和 `smart_segment_ranges()` 智能切分思路；
- `uniform/adaptive/fps/fps_change/curvestream` 抽帧算法实现；其中本期只把 `fps_change` 与 `curvestream` 暴露为生产任务级选择；
- CurveStream 的运动/曲率评分；
- `VectorStore.search/upsert/exists` 抽象和多字段过滤思路。

XiheVideo 已提供可复用的：

- `AgentService`、`QueryEngine` 和 Tool Executor；
- AgentTask、预算、取消、工具结果持久化和子任务能力；
- 动作、对象、OCR、ASR、声音、事件、VLM 等底层工具；
- 因果意图字段和初版 `CausalPhaseController`。

### 1.2 当前必须明确列为 P0 的缺口

1. **状态转移缺口：** 当前控制器在 `anchor_confirm` 声明可选
   `expand_similar_occurrences`，但转移表不允许该边；本方案冻结为独立
   `embedding_decision` 阶段，从结构上消除非法转移。
2. **跳过分支语义缺口：** 当模型在高质量 seed 后选择 `skip_embedding`，验证一旦开始，
   可选扩展分支应关闭，轨迹不能继续显示未决的 embedding 分支。
3. **真实工具池缺口：** 当前基础注册表没有正式的 `locate_video_candidates`、`expand_similar_occurrences`、`verify_video_candidate`、`retrieve_causal_evidence`、`check_causal_sufficiency` 等 canonical facade；测试中手工注入工具不等于生产可用。
4. **能力过滤缺口：** 只按 `required_capabilities` 过滤可能把验证和因果证据工具排除；因果任务必须按 `localization/verification/causal_evidence` 三类角色做硬能力检查。
5. **结果契约缺口：** 仅有 `status=succeeded` 不能推进因果阶段；必须校验 seed/anchor、实际字段覆盖、`before/target/after` 和 `CausalEvidencePacket`。
6. **充分性执行缺口：** `check_causal_sufficiency` 不能只是模型可见工具；必须由 Controller 在回答前代码调用并通过 `before_final_answer`。
7. **意图识别缺口：** “结果是什么、为了什么、谁导致、如果没有、假设”等表达必须稳定映射到因果问题类型。
8. **预处理缺口：** 需要先轻量扫描，再智能切分；切分后正式抽帧必须按任务在 `fps_change` 与 `curvestream` 间显式选择。当前配置与执行路径不一致，不能继续使用项目名 `xiherag` 代替算法名。
9. **轻量扫描运动峰值量化缺口：** 当前只写“粗运动峰值”，智能切分函数也没有真正消费可追踪的峰值结果；缺少 `motion_score`、视频内自适应阈值、局部峰值检测、峰值合并/最小距离和降级语义，也没有明确其与正式抽帧 `change_threshold` 的隔离，无法保证跨视频可复现。
10. **候选选择与回退缺口：** 固定 Top-K 会把数量上限误当成相关性标准；必须改成基于各检索分支最高校准分的动态候选范围，并保留绝对质量下限和资源上限。定位无候选或动态合格候选全部验证失败时，共享一次 query-only 有界回退。
11. **搜索顺序冲突：** 当前 `temporal_order()` 固定为 `before → target → after`；必须按 `question_kind` 生成不同的确定性搜索顺序。
12. **跨分片映射缺口：** 当前方案只声明可以跨 shard，尚未定义局部时间、全局 PTS、source shard/window lineage 和跨 shard occurrence 合并规则。
13. **验证职责混叠：** 当前验证链路没有独立 BoundaryRefiner 契约，容易让 verifier 同时修改事件语义和精确边界。
14. **回放协议缺口：** transcript 只有名词，没有 append-only action ledger、digest、孤立 tool call、重执行与结果一致性规则。
15. **状态与数据库缺口：** 当前错误分类过粗，尚不能表达 `provider_unavailable`、`not_indexed`、`partial`、`stale`、`searched_complete` 等覆盖和阶段状态，也没有表、唯一键与可见性规则。
16. **长视频验收缺口：** 必须加入超过两小时的 CFR/VFR、PTS 单调、跨 shard、overlay 隔离、第一候选错但后续候选正确、fallback 一次额度和 feature flag 回归。

本方案把上述缺口转成明确的阶段、接口和验收项，暂不执行实现。

### 1.3 本轮六项要求及运动峰值补充约束的冻结落点

| 用户要求 | 架构落点 | 实施阶段 | 关键验收 |
|---|---|---|---|
| 因果问题先用动作/任务等工具初定位 | §5.1、§5.3、§6 | Phase 1–2 | 第一个有效外部工具属于 localization；无 fresh anchor 不得回答 |
| `fps_change` 与 `curvestream` 可配置切换 | §3.1、§3.6 | Phase 3 | 请求策略不被静默改写；profile hash、算法版本与 checkpoint 可追溯 |
| 使用 XiheVideo 形式的企业级 Agent | §4 | Phase 4 | 单一 AgentService/QueryEngine；权限、预算、取消、ledger、replay 完整 |
| 智能切分并并发处理多个视频 | §3.3、§3.5 | Phase 3–4 | 公平调度、资源 lease、背压、故障隔离、CAS 发布 |
| 切分前轻扫，切分后正式抽帧 | §3.2、§3.6 | Phase 3 | 全视频 scan 一次；正式抽帧只复用 manifest/segment |
| 轻量扫描运动峰值自适应量化 | §3.1、§3.2、§3.3、§9.4 | Phase 3 | 使用视频内 P95/robust-z；2 秒最小距离、1 秒合并窗口；不得复用 `change_threshold`；结果可复现可追踪 |
| 初定位 + 可选 embedding 融入 ReAct | §5.1、§5.4、§5.5 | Phase 2 | 模型提议、服务端复核、embedding 不越权、动态合格候选/唯一 fallback/验证闭环 |

### 1.4 只读源码审计：当前实现与目标设计差异

以下结论用于限定实施起点，不表示目标能力已经存在。审计日期为 2026-08-10；路径和行号
用于后续实施前复核，源码变化后必须重新生成基线清单。

| 领域 | 当前实现（已核实） | 目标差距与本计划落点 |
|---|---|---|
| 主 Agent | XiheVideo 已有 `AgentService → QueryEngine → model tool_choice=auto → ToolExecutor`，覆盖工具过滤、权限、预算、缓存、重试、审计、任务和子 Agent；见 `agent/services/agent_service.py:151-228`、`agent/query/modelClient.py:231-293`、`agent/query/QueryEngine.py:30-340`、`agent/services/tools/toolExecution.py:49-217,274-358,422-590` | 保留兼容入口和 XiheVideo 主权；把 phase、ledger、replay、supervisor、Observation 投影从过重的 QueryEngine/服务中拆成企业级 runtime。XiHeRAG 辅助 Agent 不迁移 |
| 生产因果工具 | 已有初版 causal contracts/controller，但 canonical 工具没有进入基础 registry；现有测试通过动态注入假工具，见 `agent/tool_registry.py:30-55`、`tests/test_causal_react_route.py:101-161` | Phase 1 注册真实 localization/embedding/verification/causal/sufficiency facade，并让生产池与测试池使用同一契约 |
| 因果状态推进 | `observe_localization()` 未把空候选判失败；`observe_causal_evidence()` 对非失败结果即可推进，没有独立充分性执行，见 `agent/query/causal/phase_controller.py:121-128,151-158` | 用 typed Observation、字段覆盖、显式 `CausalPhase`、代码持有的 `SufficiencyPolicy/before_final_answer` 失败关闭 |
| 事件搜索 | `search_events` 只是字符串包含查询，见 `agent/tools/video_tools.py:1497-1517` | 不再把它冒充向量检索；迁入纯 `EmbeddingRetrievalService`，通过 `search_video_embeddings/expand_similar_occurrences` 只返回候选 |
| XiheVideo 抽帧 | 配置入口存在，但 `_extract_frames_range` 和 provider 路径实际强制 CurveStream，见 `agent/config.py:92-102`、`agent/tools/video_tools.py:312-334`、`agent/providers/video_providers.py:125-151` | 实现任务级 `fps_change|curvestream` 真实分派；参数 hash 参与帧键、checkpoint 和 revision，禁止静默改写 |
| XiHeRAG 抽帧 | 实际支持 `uniform/adaptive/fps/fps_change/curvestream`，见 `xiherag/config.py:29-62`、`xiherag/processor.py:495-552`；但 CurveStream 的 `queue_size/max_frames` 当前未真正生效，见 `xiherag/processor.py:520-532`、`xiherag/video_tools.py:583-629,723-766` | 只迁入算法，不迁入单体 Processor；本期生产只开放 `fps_change|curvestream`，修复限流并把完整 profile hash 纳入幂等和失效规则 |
| 轻扫和切分 | XiheVideo 对超长视频使用固定等长窗口；分段帧索引后存在提前返回，可能跳过音频/VLM/规则/事件，见 `agent/services/video_analysis_service.py:185-209,418-510,788-797` | 增加 `LightweightScan → ScanManifest → SegmentPlan → ProcessingShard → AnalysisWindow`；required stages 完成前不得发布 readiness |
| XiHeRAG 智能切分 | 有 scene/silence/black 边界和物理切片骨架，见 `xiherag/processor.py:230-360`、`xiherag/video_tools.py:131-324`；但会多次扫描全视频、默认关闭、segment 串行、没有 ScanManifest | 复用边界思想，改造成一次逻辑低清/低 FPS 扫描和版本化 manifest；默认虚拟计划，只有 provider 需要时才物化分片 |
| 并发 | XiheVideo 只有单视频固定窗口并发，视频 worker 实际并发度为 1；XiHeRAG 多 worker 可领任务但单视频 segment 串行，见 `agent/workers/video_worker.py:56-100`、`scripts/run_workers.py:24-47`、`xiherag/processor.py:319-493` | 两级调度：租户公平多视频队列 → 单视频 shard pool → CPU/GPU/IO/provider semaphore；补 heartbeat、背压、取消和 revision CAS |
| 时间轴 | XiheVideo 以 `start_ms + frame_index × step` 推算；XiHeRAG stream copy 后以计划切点加局部 offset，见 `agent/providers/video_providers.py:171-225`、`xiherag/video_tools.py:287-368,465-469,570-575,620-624` | 新增真实 decoder PTS 映射；VFR/B-frame/GOP 偏移必须以 `actual_first_pts/timeline_origin/mapping_version` 校正，用户答案只读全局 PTS |
| Event/Occurrence | XiheVideo 当前 `Event` 是单范围对象；`create_event()` 每次生成新 UUID，查询只按时间排序，见 `agent/models.py:225-240`、`agent/tools/video_tools.py:1402-1494`、`agent/services/repository.py:381-397` | 新增 append-only `ActionObservation → complete-link/medoid → EventOccurrence → CanonicalEvent` repository；跨 shard 连续动作只生成一个 occurrence |
| 向量能力 | XiHeRAG 已有 SQLite/LEANN/Milvus VectorStore 和多模态检索，见 `xiherag/vector_store.py:28-515`、`xiherag/processor.py:431-474,675-786`、`xiherag/retrieval.py:47-91,245-293,586-712`；但 SQLite 直接保存 `vector_json`，LEANN 以 SQLite 为事实源且候选前未按租户/版本隔离，Milvus 缺少 generation/manifest/schema 与归一化校验；当前也没有 Retrieval Seed、Query+Seed 双路召回或独立票字段 | 只迁入纯检索 port；生产实际向量只写 Milvus，PostgreSQL 只保存逻辑记录、manifest、版本和状态；补齐模型/维度/归一化/`similarity_contract_id`/generation 一致性以及原始 Query + Seed 独立召回，禁止工具生成答案或事实状态 |
| revision 与清理 | 同 `video_id` 重导入主要清数据库，旧派生文件可能残留；XiHeRAG 重建脚本也未完整清理 text/graph/物理媒体/远端向量，见 `agent/services/video_analysis_service.py:78-83`、`xiherag/scripts/rebuild_video_index.py:27-30` | 以 `video_revision + processing_profile_hash + index_generation + model_version` 为全链路幂等边界；新 revision 原子发布后再引用计数/TTL 回收旧派生物 |

审计结论冻结为：现有能力优先复用，但任何“已有配置”“已有测试 facade”或“已有切片文件”
都不能被写成生产目标已完成。Phase 0 必须先把上述差距转成可执行基线测试和 schema
版本，之后各阶段才允许声明完成。

## 2. 合并后的总架构

```mermaid
flowchart TB
    U["上传/注册视频"] --> OV["OriginalVideo\n唯一媒体与 PTS 权威"]
    OV --> J["VideoJob"]
    J --> P["冻结 ProcessingPolicySnapshot"]
    P --> S["切分前 LightweightScanner"]
    S --> M["ScanManifest"]
    M --> SP["SmartSegmentPlanner\nSegmentPlan"]
    SP --> PS["ProcessingShard\n无重叠、无缺口"]
    PS --> B["VideoBatchScheduler"]
    B --> W["并发 ShardWorker"]
    W --> AW["AnalysisWindow\n允许 2~5 秒上下文重叠"]
    AW --> C["按需 PhysicalSegment\n实际首尾 PTS 映射"]
    C --> F["FrameStrategyRegistry"]
    F --> X["fps_change\n基础 FPS + 变化触发补帧"]
    F --> K["curvestream\n运动 + 曲率评分"]
    X --> MM["ASR/OCR/Caption/Action/Object/Sound 原始输出"]
    K --> MM
    MM --> AO["ActionObservation / EvidenceSpan"]
    AO --> TM["映射原视频全局时间"]
    TM --> CL["去重 + complete-link/medoid 聚类\n主体/客体/轨迹/生命周期连续性"]
    CL --> VC["verify_candidate\n只验证事实"]
    VC --> RB["refine_span_boundary\n只修正时间"]
    RB --> EO["EventOccurrence\n回答与因果推理单元"]
    AO --> EP["EvidenceProjector"]
    EO --> EP
    EP --> VI["Sparse Indexer + EmbeddingRecord"]
    VI --> PG["PostgreSQL\ncanonical metadata + manifests"]
    VI --> MV["Milvus\nfloat vectors + ANN"]
    PG --> R["CAS 原子发布 base_index_revision/basic_ready"]
    MV --> R

    R --> A["XiheVideo AgentService"]
    A --> Q["QueryEngine 主 VLM ReAct"]
    Q --> IC["IntentRouter + CausalPhaseController"]
    IC --> L["工具初定位：动作/任务/人物/对象/OCR/ASR/声音"]
    L --> LR["规范化 + RRF + NMS + 动态合格候选\nK_probe/K_cap 仅作资源上限"]
    LR -->|有 seed| D{"模型提议是否需要 embedding 扩展"}
    LR -->|无候选且未回退| QF["一次 query-only 有界 fallback"]
    D -->|skip| V["verify_candidate"]
    D -->|use| E["VideoEmbeddingSearchTool\n原始 Query + Retrieval Seed 双路扩展"]
    E --> V
    QF --> V
    V --> ER["必要时 refine_span_boundary"]
    ER --> SEL["selected EventOccurrence anchor"]
    SEL --> T["按 question_kind 的 TemporalSearchPlan"]
    T --> CE["CausalEvidencePacket"]
    CE --> SG["SufficiencyPolicy + ClaimAudit"]
    SG -->|通过| AN["结构化因果回答"]
    SG -->|可授权且仍有缺口| MX["同一主 VLM 一次媒体增强"]
    MX --> SG
    SG -->|不足/失败| UN["unresolved / answered_with_limitations"]
```

### 2.1 权威边界

| 层 | 唯一职责 | 明确禁止 |
|---|---|---|
| `XiheVideo AgentService` | 任务、租户、权限、预算、生命周期 | 直接绕过 QueryEngine 生成答案 |
| `QueryEngine` | 主 Agent ReAct、观察编排、回答请求 | 直接访问物理向量集合或修改可信 scope |
| `CausalPhaseController` | 因果阶段和工具白名单硬门禁 | 由模型自行宣布阶段完成 |
| 高层 causal facade | 将底层模型/索引适配为统一结构化结果 | 生成最终答案或提高证据等级 |
| Worker/Provider | 执行 ASR、OCR、动作、向量、VLM 等单一能力 | 写入 canonical answer/sufficiency |
| `SufficiencyPolicy` | 判断证据是否达到可回答条件 | 依据语言流畅度替代证据 |
| PostgreSQL | canonical evidence、EmbeddingRecord、索引 manifest、版本、状态与血缘权威 | 保存实际浮点向量数组或充当 ANN 引擎 |
| Milvus | 实际浮点向量、ANN 索引和召回前置过滤字段 | 成为 canonical evidence/答案权威或绕过 PostgreSQL manifest 发布 |
| 对象存储 | 原视频、派生片段、图片、音频和证据文件 | 保存查询状态、关系或向量索引发布状态 |

XiHeRAG 只贡献算法和 port；不迁移它的辅助 Agent、独立回答循环、权限体系或会话状态。

## 3. 视频预处理总流程

### 3.1 任务创建与策略冻结

创建 `VideoJob` 时必须同时生成：

```text
video_id
source_checksum
media_fingerprint
timeline_version
policy_snapshot_id
config_hash
```

`ProcessingPolicySnapshot` 至少包含不可变的 `FrameSamplingProfile` 快照：

```text
frame_sampling_method: fps_change | curvestream
base_fps / sample_mode
frame_strategy_fallback: fail_closed | explicit_fps_change
max_frames / min_interval_ms
change_threshold / scene_threshold / change_supplement_limit
curvestream_lambda / gamma / k_transition / k_key
curvestream_queue_size / max_frames
sampling_profile_hash / frame_algorithm_version
scan_resolution / scan_step_ms
motion_peak_method: optical_flow_mean | normalized_gray_diff
motion_peak_algorithm_version
motion_peak_percentile / motion_peak_z_threshold
motion_peak_min_distance_seconds / motion_peak_merge_window_seconds
motion_peak_normalization_version
smart_segment_min/max_seconds
max_video_concurrency / max_segment_concurrency
max_stage_concurrency_by_resource
pre_scan_version / segmentation_version
strategy_version
```

之后任何全局配置修改都不影响当前 job；重新处理必须生成新的 snapshot 和 revision。
`motion_peak_*` 字段只由切分前 `LightweightScanner` 读取；正式抽帧的
`change_threshold/scene_threshold/change_supplement_limit` 不得作为其别名、默认值或运行时覆盖。
`frame_sampling_method=fps_change` 表示先按基础 FPS 取样，再由场景/运动变化触发受
`max_frames` 和 `min_interval_ms` 约束的补帧；`frame_sampling_method=curvestream`
表示使用运动项与曲率项的版本化打分和双阈值状态机。算法可吸收 XiHeRAG 的实现，
但生产枚举不得使用项目名。现有 `FfmpegPreprocessProvider` “无论请求何种策略都强制
CurveStream”的行为必须删除；兼容层只能把旧配置显式映射到上述两个算法名，不能
静默改写调用者的选择。`uniform/adaptive/fps` 仅保留为离线基准或旧数据迁移能力，
本期不得由在线生产任务直接选择；`auto/hybrid` 留在本期范围之外。

### 3.2 切分前轻量扫描

`LightweightScanner` 只执行一次低成本扫描，输出持久化 `ScanManifest`：

```text
ffprobe 元数据
低分辨率场景变化
静音区间
黑场区间
motion_score 方法、算法版本和归一化版本
motion_score 分布：median / MAD / P95 / sample_count
motion_peak_groups:
  - peak_id / timestamp_ms / source_start_ms / source_end_ms
  - score / percentile / robust_z_score / merge_group_id
coverage_ranges / gap_ranges
扫描分辨率/步长
source checksum
timeline_version
scan version/config hash
status: succeeded | partial | failed
fallback_reason
```

扫描失败时可回退固定边界，但必须保留 `partial`、稳定原因码和缺失覆盖范围，不能伪装成“没有场景变化”。

#### 3.2.1 运动峰值定义与自适应阈值

“粗运动峰值”是切分前轻量扫描的统计信号，不是正式抽帧阶段的画面变化分数，也不是
动作已经发生的语义结论。每个低分辨率连续帧对在扫描步长上计算一个归一化
`motion_score(t)`，初期允许二选一，具体方法和版本必须写入 `ScanManifest`：

```text
optical_flow_mean:
  raw_flow_score(t) = mean(||flow_t(x, y)||)
  motion_score(t) = normalize(raw_flow_score(t), scan_resolution)

normalized_gray_diff:
  motion_score(t) = mean(abs(gray_t(x, y) - gray_{t-1}(x, y))) / 255.0
```

光流的 `normalize` 必须按扫描分辨率（例如帧对角线或等价的固定尺度）执行，并将
规则写入 `motion_peak_normalization_version`；灰度差固定按 `255.0` 归一化。这样同一
视频的阈值统计不会被扫描尺寸的偶然变化静默改变。

扫描帧上的候选点必须先满足局部极大值条件，再进入阈值和时间去重；不得把每一帧
超过阈值都当成独立峰值。每个视频只使用自身有效样本计算分布统计：

推荐初始峰值规则为视频内自适应判定，而不是固定绝对阈值：

```text
score_threshold = percentile(all_motion_scores, 0.95)
robust_z_score(t) = 0.6745 * (motion_score(t) - median) / MAD
is_peak(t) = motion_score(t) >= score_threshold
            OR robust_z_score(t) >= 3.0
```

其中 `MAD=median(abs(motion_score - median))`，`MAD=0` 或有效样本不足时只使用
percentile 分支，并记录 `degraded_reason`；如果连 percentile 所需的有效样本都不足，
manifest 必须标记 `insufficient_scan_samples`，而不是伪造峰值或把结果解释为无事件。
“有效样本不足”的判定必须由 `motion_peak_algorithm_version` 固定（或由快照中的显式
参数固定），并保存实际 `sample_count`；不得由运行时临时启发式改变。
候选峰值的时间处理必须确定性地分两步执行：先将间隔不超过
`motion_peak_merge_window_seconds=1` 的候选合并为一个峰值组，代表点取组内最高分；
再对峰值组代表点执行 `motion_peak_min_distance_seconds=2` 的非极大值抑制，冲突时保留
分数更高者，分数相同则保留时间更早者。每个峰值组都保留成员、首尾范围、代表分数和
抑制/合并原因。推荐初始配置为：

```yaml
motion_peak_percentile: 0.95
motion_peak_z_threshold: 3.0
motion_peak_min_distance_seconds: 2
motion_peak_merge_window_seconds: 1
```

`motion_peak_percentile`、`motion_peak_z_threshold`、峰值方法及算法/归一化版本、样本数量、
median/MAD/P95、峰值组及 coverage/gap 必须持久化。该信号只作为
`SmartSegmentPlanner` 的软边界候选和资源分配依据：不能因为出现峰值就直接生成
`EventOccurrence`，也不能因为没有峰值就断言没有动作。

`change_threshold`（例如 `18.0`）只属于正式 `fps_change` 抽帧阶段的帧变化检测，不能
用于轻量扫描的运动峰值判定。两套阈值必须在配置、schema、trace 和验收测试中分开命名，
避免把正式抽帧参数误当成视频级运动异常阈值。为避免字段语义混淆，`ScanManifest` 的
分数在逻辑上属于 `scan_motion_score`/`scan_motion_peak` 命名空间，`FrameSelection` 的
`motion_score` 属于正式抽帧（实现层可标记为 `frame_motion_score`）；二者不得在同一列
或同一统计口径下混用。

### 3.3 智能切分

`SmartSegmentPlanner` 综合场景边界、静音、黑场、经过自适应阈值筛选并完成距离合并的
运动峰值组及最小/最大时长约束，输出：

```text
SegmentPlan
  - segment_id
  - start_ms/end_ms（半开区间）
  - source_scan_manifest_id
  - processing_shard_id
  - semantic_boundary_refs
  - motion_peak_refs
  - boundary_decision_refs
```

`processing_shard` 只用于并发、重试和检查点；`scene/semantic_event` 才用于语义和因果推理。`before/target/after` 扩窗允许跨 shard。

运动峰值组只是加权边界候选：planner 从 `ScanManifest` 读取 `motion_peak_groups`，将其与
scene、静音、黑场和最小/最大时长约束联合评分，并记录每个峰值是 `adopted`、`merged` 还是
`ignored`。planner 不得为消费峰值再次执行全视频扫描，不能按每个峰值机械切分，也不能把
峰值时间直接当作事件边界。

### 3.4 跨 shard 与 analysis window 时间映射

所有持久化范围使用全局媒体 PTS 的半开区间 `[start_ms, end_ms)`；局部时间只作为
解码和 provider 调用的派生值。每个局部 observation 必须保存：

```text
AnalysisWindowMapping
  - source_shard_id / source_window_id
  - local_start_ms / local_end_ms
  - absolute_start_ms / absolute_end_ms
  - first_pts / last_pts / time_base
  - media_fingerprint / timeline_version / revision_id
  - source_artifact_id / mapping_digest
```

映射规则：

- `absolute_ms = shard.absolute_start_ms + local_ms` 只适用于通过 PTS 校验的 CFR；VFR
  必须使用实际解码 PTS 映射，不能用帧号除以平均 FPS 推导时间。
- observation 跨 shard 时先拆成 fragment；合并后保留全部 fragment、shard、window、
  evidence 引用和原始范围，不能只保留并集。
- 跨 shard occurrence 只有在主体连续、语义兼容、时间连续且中间 coverage 完整时才能
  合并；处理边界不得裁剪 canonical occurrence。
- `timeline_version`、`media_fingerprint` 或 revision 不一致时拒绝合并，并记录
  `cross_timeline_mapping_rejected`。
- scene 与 semantic_event 通过时间重叠关联 processing shard，不得把 shard ID 当作
  事件 ID、场景 ID 或因果节点 ID。

#### 3.4.1 分片与媒体对象必须分离

| 对象 | 是否物理媒体 | 时间语义 | 生命周期与用途 |
|---|---:|---|---|
| `OriginalVideo` | 是，且只保存一份权威副本 | 原视频 PTS 权威 | 不可变；以 `source_checksum/media_fingerprint` 标识版本 |
| `SegmentPlan` | 否 | 虚拟切分计划 | 保存 planner 版本、边界依据与 shard 清单；新 revision 不覆盖旧计划 |
| `ProcessingShard` | 默认否 | 连续、无重叠、无缺口的处理范围 | 只承担并发、重试、检查点和取消；不作为事件边界 |
| `AnalysisWindow` | 默认否 | shard 前后扩展的分析范围，可重叠 | 为跨边界动作提供上下文；默认前后各 2～5 秒并裁剪到原视频范围 |
| `PhysicalSegment` | 是，但按需生成 | 带实际解码/封装 PTS 映射的派生缓存 | 仅供要求独立文件的模型/provider；可重建、版本化、可清理 |
| `DisplayClip` | 是，但按需生成 | 用户播放范围 | 只用于证据展示；可带上下文补白，但不改变事实边界 |

冻结规则：

- `SegmentPlan` 默认只保存数据库元数据，不预生成全部 MP4。
- 文件系统、对象存储、MinIO、S3 或 OSS 保存原视频和派生媒体；生产 PostgreSQL 只保存 `storage_key`、校验和、时间映射和关系，不保存视频 BLOB，本地开发 SQLite 也遵守相同媒体引用规则。
- `PhysicalSegment.storage_key` 至少包含 `video_id/source_checksum/segment_plan_version/physical_segment_id`，避免不同源版本或策略互相覆盖。
- 派生媒体采用引用计数与 TTL 联合清理：活动任务、未过期答案引用、人工审核和固定审计快照持有引用时禁止删除；引用归零且超过 TTL 后可回收，之后可从 `OriginalVideo` 重建。
- 删除派生缓存不得删除 `ActionObservation`、`EventOccurrence`、证据血缘或历史 revision；只把不可读取的 artifact 标记为待重建。

#### 3.4.2 原视频全局时间轴与 stream-copy 偏移

所有对象必须明确以下字段：

```text
requested_start_ms / requested_end_ms
actual_first_pts_ms / actual_last_pts_ms
timeline_origin_ms
local_start_ms / local_end_ms
global_start_ms / global_end_ms
source_timebase
timestamp_mapping_version
```

含义如下：

- `requested_*`：planner 希望裁取的原视频全局范围。
- `actual_first_pts_ms/actual_last_pts_ms`：实际物理文件中可解码首帧和末帧映射回原视频后的 PTS。
- `timeline_origin_ms`：该派生媒体局部时间零点在原视频时间轴上的实际来源；优先取已验证的首帧 PTS 映射，而不是请求切点。
- `local_*`：模型相对于当前 `AnalysisWindow/PhysicalSegment` 报告的时间。
- `global_*`：映射后的原视频 PTS 范围，是 occurrence、证据和答案唯一可用的媒体时间。
- `source_timebase` 与 `timestamp_mapping_version`：保证整数毫秒转换、VFR、转码和重建可复现。

若派生文件保留原始 PTS，则使用：

```text
global_start_ms = pts_to_ms(local_start_pts, source_timebase, timestamp_mapping_version)
global_end_ms   = pts_to_ms(local_end_pts,   source_timebase, timestamp_mapping_version)
```

若派生文件时间戳从零重写，则使用：

```text
global_start_ms = timeline_origin_ms + local_start_ms
global_end_ms   = timeline_origin_ms + local_end_ms
```

其中 `timeline_origin_ms` 必须由实际首个可解码 PTS 或显式转码映射表确定。FFmpeg `stream copy` 会受关键帧/GOP 限制产生提前或延后切点，因此禁止把 `requested_start_ms + local_time` 或 `segment.start_ms + local_time` 当作唯一公式。映射失败、时间非单调、checksum 不匹配或 mapping version 过期时，该观察必须进入 `invalid/stale`，不得参与聚类、验证或答案。

### 3.5 多视频并发

采用两级调度：

```text
租户公平队列
  → 多视频 job 并发
      → 单视频 segment 并发
          → stage 内模型/IO 资源限流
```

资源池必须分别管理：

- GPU 显存和模型并发；
- CPU/FFmpeg 并发；
- 磁盘读写；
- 远程 provider 连接数；
- PostgreSQL 元数据事务、Milvus generation 构建与发布。

调度器禁止对全部视频或全部 segment 直接执行无界 `gather`。它维护租户公平队列、
每资源类 semaphore、可撤销 lease、队列等待 deadline 和背压；在线优先级定位任务可以
获得保留容量，但不能饿死离线 ingestion。

单视频失败只终止该 job；取消时按 batch→video→segment→stage→tool 传播，并释放
FFmpeg、GPU lease、线程池、临时文件和 provider 请求。恢复只从已提交 checkpoint
继续，重试仅适用于声明为 idempotent 且错误分类为 transient 的 stage。最终发布使用
revision CAS；任一 required stage 未完成时不允许部分发布 `basic_ready`。

### 3.6 切分后正式抽帧

正式抽帧只读取 `ScanManifest` 和当前 segment，不得重复全视频扫描。统一输出 `FrameSelection`：

```text
frame_id
timestamp_ms / pts
strategy_name / strategy_version
source: base | change | scene | curvature
quality_state: clear | blurred | discard | accepted
score / motion_score (frame_motion_score) / curvature_score
metadata / provenance
```

动态策略：

| `frame_sampling_method` | 实际策略 | 本期生产语义 |
|---|---|---|
| `fps_change` | 基础 FPS 帧 + scene/motion change 触发补帧 | 当前文档中的动态变化抽帧基线；受 `max_frames/min_interval_ms` 限制 |
| `curvestream` | CurveStream 运动 + 曲率评分 | XiHeRAG 曲率能力迁入后的第二种显式策略；保存阈值、状态和分数 |

CurveStream 方案必须解决：`queue_size` 真正生效、`max_frames` 真正限流、分数和状态结构化入库、参数变化生成新 `sampling_profile_hash/strategy_version`。`fps_change` 也必须把基础帧、变化补帧、触发原因和实际限帧结果结构化入库；两种策略的任何参数变化都必须使旧 checkpoint 失效并创建新处理 revision。

正式 `fps_change` 的 `change_threshold/scene_threshold` 与轻扫的
`motion_peak_percentile/motion_peak_z_threshold` 属于两个不同阶段、不同统计对象和不同
失败语义的参数：前者控制 segment 内补帧，后者控制视频级扫描信号；二者不得共享同一个
配置字段、默认值或运行时覆盖逻辑。

两类策略必须实现同一 `FrameStrategy.extract(segment, snapshot, scan_manifest)` 协议。
正式抽帧可以读取本 segment 对应的轻扫信号，但不得重新运行全视频 scene/silence/black
扫描。未知策略、非法参数或策略输出越过 `max_frames` 时失败关闭；只有 snapshot 明确
配置 `frame_strategy_fallback=explicit_fps_change` 时才允许从 `curvestream` 回退，并必须产生新的
`effective_strategy_name`、`fallback_reason` 和 trace 事件。

### 3.7 多模态索引与 readiness

正式抽帧后并行生成：

```text
audio → ASR / speaker / sound event
frames → OCR / caption / action / object / track
all evidence → EvidenceProjector / lineage
evidence → sparse index + text/visual/frame-visual EmbeddingRecord
EmbeddingRecord → Milvus actual vectors + ANN/index filtering fields
```

多模态向量化必须为每个通道冻结 `model_id/model_version/input_modality/encoder_role/dimension/normalization/similarity_contract_id/index_generation`。同维但不同模型空间不得混存或比较；`text`、`visual`、`frame_visual` 的 evidence/query/retrieval-seed 编码角色必须由 `similarity_contract_id` 明确允许。向量生成失败、非有限数值、维度不符或模型 fallback 未获准时，不能把对应 `EmbeddingRecord` 标记为 ready。

生产存储职责不可互换：

| 存储 | 保存内容 | 明确禁止 |
|---|---|---|
| PostgreSQL | canonical evidence、`EmbeddingRecord`、`vector_index_entries`、`index_manifests`、`base_index_revision`、版本、状态、校验和与血缘 | `float[]`、JSON/BYTEA 向量载荷或任何实际 embedding 数组 |
| Milvus | 实际浮点向量、ANN 索引，以及 tenant/video/revision/timeline/channel/model/contract/generation/status 等召回前置过滤字段 | 取代 PostgreSQL 成为 evidence、manifest 或发布状态权威 |
| 对象存储 | 原始视频、视频片段、图片、音频和其他证据文件 | 保存数据库关系或向量发布状态 |

SQLite/LEANN 只允许本地开发、单元测试或离线实验；生产环境不得在 Milvus 故障时把向量降级写入 PostgreSQL、SQLite 或本地 sidecar。Milvus 不可用时保留 canonical evidence 和待投影状态，索引 generation 标记 `failed_retryable|unavailable`，不得发布新的 `base_index_revision`。

`base_index_revision` 只在以下条件全部满足后通过 PostgreSQL 事务/CAS 原子发布：

1. PostgreSQL 中该 revision 引用的全部 required `index_manifests` 已完成且 immutable；
2. 每个 Milvus collection/partition/index generation 已 load 且可查询；
3. PostgreSQL manifest 与 Milvus 的行数、模型、维度、归一化、metric、schema、过滤字段和 checksum/digest 一致；
4. ACL/scoped ANN、抽样向量读取、缺失/孤儿记录与 coverage readiness 验证全部通过；
5. 发布失败不会改变当前 active `base_index_revision`，后台新 revision 也不得在同一查询中静默混入。

所有 required stage 到达终态、coverage 聚合完成并通过上述向量 readiness 后，才发布 `basic_ready`。问答固定读取一个已发布的 `base_index_revision`；单条 `segment.ready`、`exists(any)` 或 Milvus collection 存在都不能证明索引完整。

## 4. 企业级 XiheVideo Agent Runtime 方案

### 4.1 主 Agent 形态

主 Agent 采用 XiheVideo 的形式：

```text
AgentService
  → QueryEngine
    → AgentRuntime loop
      → IntentRouter
      → PhaseController
      → ToolRegistry/ToolExecutor
      → BudgetManager
      → CancellationManager
      → Transcript/Replay/Observability
```

参考 Claude Code 的 `AgentDefinition`、任务状态、工具生命周期、父子取消、durable transcript 和 supervisor 思想，但不迁移 shell/git/终端等业务工具。

### 4.2 AgentDefinition 与工具权限

主 Agent 定义固定为 `video_qa_orchestrator`，至少冻结：

```text
agent_id / model_id / model_version
allowed_tools / disallowed_tools
permission_policy_id
max_turns / max_depth / timeout_ms / token_budget
tenant_scope / video_scope
can_spawn_child
```

可信字段由服务端注入，模型不能覆盖 `video_id`、revision、ACL、provider、deadline 或预算。

工具生命周期固定为：

```text
registry lookup
→ alias/role resolve
→ input schema
→ trusted context injection
→ permission
→ resource acquire
→ execute
→ output schema
→ bounded projection/artifact
→ audit/transcript
```

子 Agent/Worker 只能产生结构化 Observation/Evidence，不能发布最终因果答案、修改 revision、修改 canonical evidence 或降低充分性门禁；因果路径不创建 VLM child Agent。

### 4.3 AgentRun 与显式运行循环

保留 `AgentService.run_agent_task()`、`QueryEngine.run()` 现有公开入口，内部逐步委托给
XiheVideo 原生的 `agent/runtime`，而不是引入 XiHeRAG 辅助 Agent。运行时至少包含：

```text
AgentDefinitionRegistry
AgentRunStore
AgentLoop
PhaseController
ToolPolicyEngine
ToolExecutor
BudgetManager
CancellationManager
ObservationProjector
TranscriptStore / ReplayEngine
RuntimeTelemetry
```

通用生命周期与因果逻辑阶段分离：

```text
created → planning → running
  → waiting_resource | waiting_tool | waiting_provider
  → running
  → cancelling → cancelled
  → succeeded | failed
```

`AgentRunState` 只描述运行生命周期；第 5 节的 `CausalPhase` 描述业务协议。模型不能通过
输出文本修改任一状态，所有转移由代码在验证 Observation 后提交。

### 4.4 ToolSpec、权限与 Observation 投影

每个工具必须声明：

```text
canonical_name / aliases / role / capabilities
input_schema / output_schema
read_only / destructive / idempotent / concurrency_safe
resource_class / timeout / retry_policy / max_result_bytes
allowed_scopes / permission_mode / provider_requirements
```

权限决策采用 `allow | deny | require_approval` 三态；因果在线只读工具通常为 allow，
越过 tenant/video/revision、修改 canonical evidence 或创建外部副作用的请求必须 deny 或
进入显式审批，不能由 prompt 自行授权。工具执行顺序固定为：

```text
canonical resolve → schema validate → trusted context injection
→ scope/ACL/phase/permission gate → resource lease → provider call
→ typed normalize → artifact persist → bounded Observation projection
→ transcript/telemetry → lease release
```

大型工具结果保存为不可变 artifact；主模型只接收有界 `ObservationEnvelope`。投影或
compact 只能删减展示内容，不能改写 canonical evidence、覆盖状态、时间范围、工具错误
或 verification 结果。任何 summary 都不是独立根证据。

### 4.5 持久化、回放和孤立调用

每次模型决策、phase 转换、工具开始、工具终止、预算变化、资源等待和回答门禁都写入
append-only ledger，并使用连续 `sequence_no` 和内容 digest。工具调用必须先写
`tool_call_started`，再写唯一终态：

```text
tool_call_succeeded | tool_call_failed | tool_call_cancelled |
tool_call_timed_out | tool_call_provider_unavailable
```

恢复时发现只有 started 而没有终态的调用，标记为 `orphaned/unknown_outcome`；只有工具
声明 idempotent 且重试策略允许时，才能创建新的 attempt，不能把孤立调用假设为成功。
确定性 replay 读取原 `QuerySnapshot`、已持久化 Observation、策略版本和顺序号，禁止
自动重新调用模型或 provider。显式 `reexecute` 创建新 `run_id`，通过
`reexecutes_run_id` 关联旧运行，不能覆盖旧 trace。

### 4.6 取消、预算、并行和 Supervisor

- deadline 层级固定为 tool < stage < segment < video job < batch/query；剩余时间向下继承。
- 预算同时记录 model turns、tokens、tool calls、provider cost、媒体字节、GPU 秒和 wall time。
- 只允许同一 phase 内彼此独立、无写冲突且 `concurrency_safe=true` 的定位工具并行；
  embedding、验证、边界修正、扩窗、充分性和回答必须按依赖顺序串行。
- 父级取消向所有 lease、provider request、FFmpeg process 和 worker 传播；清理完成前 run
  不能标记 cancelled。
- Supervisor 负责 heartbeat、stale lease 回收、重启恢复、最大 child depth 和 scope 继承；
  因果查询的 `can_spawn_child=false`。

### 4.7 对 Claude Code 实现方式的取舍

可借鉴 `Task.ts`、`Tool.ts`、`services/tools/toolExecution.ts`、
`services/tools/StreamingToolExecutor.ts`、`utils/abortController.ts`、`tasks/types.ts`、
`tools/AgentTool/`、`services/compact/` 与 `utils/telemetry/` 的以下思想：显式任务对象、
统一工具生命周期、组合取消信号、后台任务终态、上下文压缩和结构化 telemetry。

明确不照搬其 shell/git/file 权限语义、终端 UI、代码编辑工具、无限通用子 Agent 或把
compact summary 当事实记忆的做法。XiheVideo 必须增加视频专属的 revision/PTS/coverage、
GPU/FFmpeg 资源、证据 lineage、因果门禁和同一主 VLM 限制。

### 4.8 Claude Code 对照审计与渐进迁移边界

本阶段采用“扩展现有 XiheVideo 能力”的渐进方案，不新造平行 Runtime。下表的 Claude
Code 路径只用于机制对照；真正修改对象始终在 XiheVideo：

| 机制 | XiheVideo 当前能力与缺口 | 目标增量 | 明确不迁入 |
|---|---|---|---|
| Tool 契约 | `agent/Tool.py:112-123,130-137,149-180,183-231` 已有 ToolUseContext、ToolResult、fail-closed 默认和 alias；缺 resource class、timeout、幂等/重试、证据种类、revision/projection 约束 | 直接扩展现有 Tool/ToolSpec，增加 `resource_class/timeout_ms/idempotency/retry_policy/evidence_kind/revision_policy/projection_version`；默认并发不安全和非只读继续失败关闭 | Claude Code `Tool.ts` 中 shell/git/file-edit、终端 UI、代码目录专属字段 |
| Tool 生命周期 | `agent/services/tools/toolExecution.py:49-271` 已有 resolve、hook、schema、permission、budget、cache、retry、execute、output validation、audit；但 scope/pre-hook/permission 等早期拒绝发生在主 try 之前，tool call 只在结束时创建 | 调用入口立即持久化 `AgentToolCall + ToolAttempt` 为 pending/running；所有出口在 finally 写唯一终态、阶段耗时、拒绝原因、lease 和 orphan 状态 | 交互式代码权限弹窗和代码分类器 |
| 大结果与投影 | `agent/services/tool_result_store.py:15-128`、`toolExecution.py:618-641` 已有完整结果落盘、分页和有界模型投影 | 保留并补 checksum、schema/projection version、对象存储 URI、TTL/GC、evidence lineage；完整多模态 payload 不进入 transcript | 仅截断字符串或把 summary 当 canonical evidence |
| 并发执行 | `agent/services/tools/toolOrchestration.py:29-53` 与 `QueryEngine.py:1374-1399` 存在两套并发；`QueryEngine.py:279` 当前明确禁止 causal context 并发，前者又使用共享取消 token，固定 worker、共享 context modifier 还可能产生竞态 | 统一为 queued/streaming executor；只允许 localization phase 中相互独立的只读动作/任务/OCR/ASR/声音工具安全并发；每调用独立子 token、结果保序、资源 semaphore；context 修改由串行 reducer 提交 | Claude Code 只针对 Bash sibling 的失败规则；视频系统按依赖 DAG/resource class 决定 |
| 取消传播 | `agent/Tool.py:29-94`、`agent/services/cancellation.py:32-157` 已有 token、祖先检查、持久化取消和递归子任务取消 | 增加 parent→child token tree、timeout token、provider abort adapter 和 cleanup finalizer；状态为 `cancel_requested→cancelling→cancelled`，释放 FFmpeg/GPU/临时文件前不得声称结束 | 只取消 Python future/thread 的表面终止 |
| AgentDefinition/子任务 | `agent/tools/AgentTool/definitions.py:10-220` 已有内置/Markdown 定义与 resolve；`subagent_service.py:27-263` 已有预算、深度和 transcript 分叉；但无效定义可被静默跳过，`tools=None` 偏宽，后台 Agent 使用 daemon thread | 严格版本化、带 hash 的 fail-closed registry；明确 phase/scope/resource budget；Supervisor 登记、join、heartbeat、reaper、orphan cleanup；子 Agent 只产出 Observation/EvidenceProposal | `tools=['*']`、无限通用子 Agent、permission bubble、子 Agent 发布答案或 revision |
| Transcript/Replay | `agent/services/transcript_store.py:10-195` 已 append-only、branch、截断/脱敏；尚缺 token-aware 语义压缩、raw artifact/模型视图区分和确定性 replay | transcript 只保存决策与引用；原始 Observation 独立 artifact；压缩必须保留未完成 phase、revision、工具/投影版本；replay 默认零 provider 调用 | compact summary、子 Agent summary 或 memory 被当作视频事实 |
| Telemetry/Supervisor | `agent/models.py:309-395` 和 `toolExecution.py:361-419` 已有 tool call/lifecycle/progress 记录，但缺完整父子 span、资源/provider/GPU 阶段耗时，早期失败可能丢 trace | Run→Phase→Tool→Provider→ResourceLease span；记录 queue/permission/inference/postprocess、token/cost/GPU/FFmpeg；Supervisor 回收 stale lease 和 orphan attempt | Claude 产品/终端专属事件名和简单代码任务状态 |

参考实现中可借鉴的具体位置包括 `claude-code/src/Tool.ts:123-180,321-503,743-791`、
`services/tools/toolExecution.ts:337-356,599-733,800-1104,1171-1588`、
`services/tools/StreamingToolExecutor.ts:40-230,265-489`、
`utils/abortController.ts:16-99`、`utils/combinedAbortSignal.ts:15-46`、
`tools/AgentTool/loadAgentsDir.ts:76-126,634-746` 和 `services/compact/compact.ts`。
实施时必须重新核对具体版本，不能按行号复制代码。

Claude Code 没有、但 XiheVideo 必须自行持有的领域能力是：媒体 revision/profile/model
lineage、原始 PTS/coverage、ActionObservation/EventOccurrence/CanonicalEvent、GPU/FFmpeg/
ASR/VLM 资源 lease、轻扫与 shard DAG、因果 phase/sufficiency，以及 revision CAS/清理。

## 5. 因果 ReAct 方案（核心修复）

### 5.1 强制主干与状态

代码持有的逻辑阶段为：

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

`query_only_fallback` 也允许从 `anchor_rank` 的“无候选”分支进入，但无候选与动态合格
候选集全部未确认共享同一个布尔额度。缓存锚点只能跳过重复定位，不能跳过重新验证、revision
一致性检查或最终充分性门禁。

关键转移约束：

| 当前阶段 | 模型可见动作 | 必须满足 |
|---|---|---|
| `localization_planning` | 选择最小必要定位角色集合 | 生成结构化 `LocalizationPlan`，不得直接回答 |
| `anchor_localize` | 当前问题允许的动作/任务/人物/对象/OCR/ASR/声音定位工具 | 输出 `LocalizationObservation + RetrievalSeedSpan` |
| `anchor_rank` | 无模型工具；代码做来源校验、角色内排序、RRF、NMS 和动态候选筛选 | 产生稳定的动态合格候选集；`K_probe/K_cap` 只作资源边界，或进入唯一 fallback |
| `embedding_decision` | 结构化 `use_embedding | skip_embedding` | 至少存在一个合格 seed；服务端策略复核 |
| `expand_similar_occurrences` | `VideoEmbeddingSearchTool` | 使用冻结原始 Query + 合格 Retrieval Seed 双路召回，只输出 `CandidateSpan` 和 coverage，不能确认事件 |
| `anchor_confirm` | `verify_candidate` | 按稳定排序验证动态合格候选，最多达到 `anchor_verify_limit`；第一名失败继续下一名 |
| `query_only_fallback` | 无模型自由检索；代码调用有界事件/关键词定位器 | 查询级最多一次，仍需进入 `anchor_confirm` |
| `selected_anchor` | 无模型工具；提交唯一已确认 occurrence | revision、timeline、主体和 evidence refs 完整 |
| `boundary_refine` | `refine_span_boundary` | 仅在精确时间或关键时序关系需要时执行 |
| `temporal_expand` | `retrieve_causal_evidence` | 输出 before/target/after 或 packet 引用 |
| `evidence_assemble` | 仅内部确定性组装 | 不向模型暴露绕过入口 |
| `sufficiency_decision` | 仅内部 `check_causal_sufficiency` | minimum evidence set、冲突、覆盖均通过 |
| `media_context/media_analyze` | 同一主 VLM 的一次有界媒体增强 | policy 授权、非 hidden_intent、不能返回搜索阶段 |
| `answer_compose` | 只能请求最终回答 | 最终门禁已经通过 |

特别冻结以下修复规则：

1. 当前实现中 `optional_actions()` 在 `anchor_confirm` 暴露 embedding，但状态转移表又不允许
   `anchor_confirm → expand_similar_occurrences`。实施时应以显式 `embedding_decision` 阶段
   消除此矛盾，而不是继续增加隐式分支。
2. 验证开始后 embedding 分支永久关闭；轨迹必须记录请求决策、有效决策、改写原因和
   `embedding_policy=skipped|used|required|unavailable`。
3. embedding-before-localization 必须在执行层拒绝，工具 handler 调用次数必须为 0。
4. 工具返回 `status=succeeded` 但缺少必需 schema、coverage、seed/anchor 或 source refs
   时，不得推进 phase。
5. 第一名验证失败必须继续动态合格候选集中的下一名，直到候选耗尽或达到
   `anchor_verify_limit`；不得把最高相似度候选直接当事实，也不得为凑固定 K 引入阈值外候选。
6. 无候选和动态合格候选集均未确认只允许共享一次 query-only fallback；fallback 不是
   embedding，也不是让主 VLM 扫描完整视频。
7. `answer_compose` 不能由模型自然语言直接触发，必须由 `SufficiencyPolicy`、
   `ClaimAudit` 和 `before_final_answer` 共同触发。

### 5.2 用户给出的标准轨迹

```text
Decision: 需要先确认“车辆突然停车”发生在哪里。
Action: locate_with_small_model
Observation: 发现 03:12–03:18、08:41–08:48 两个 coarse seed，主体有歧义。

Decision: 需要通过冻结的原始 Query + Retrieval Seed embedding 找到独立 occurrence，并消除重复帧。
Action: expand_similar_occurrences
Observation: 形成三个时间聚类，03:12 聚类相关性最高。

Decision: 相似度只能表示相关，必须验证事件是否真实发生。
Action: verify_candidate
Observation: 确认 03:13–03:16 车辆急停。

Decision: 问题询问原因，需要检索急停前的状态、动作和声音证据。
Action: retrieve_causal_evidence
Observation: 行人进入车道，视觉证据与刹车声时间一致。

Action: final_answer
```

这条轨迹的关键不是固定调用顺序，而是：模型只能在代码开放的阶段选择动作；相似度、验证和因果证据的语义不能互相替代。

### 5.3 初定位工具分流

| 问题/实体 | 首选定位角色 | 结果 |
|---|---|---|
| 动作/状态 | 动作识别、任务/活动识别 | 粗动作 seed |
| 人物/对象 | 检测、跟踪、关系工具 | 主体/客体候选 |
| 字幕/标牌 | OCR | 文本时间 span |
| 台词/说明 | ASR、说话人 | 词/句时间 span |
| 声音线索 | 声音事件、音频分析 | 声音 seed |
| 复合因果问题 | 最小必要定位工具组合 | 统一 anchor candidate |

动作/状态查询与所有因果查询都遵守 localization-first：没有同一 `QuerySnapshot` 下 fresh、合格且仍需重新验证的缓存 seed 时，必须先调用匹配的专业定位工具。定位工具产生的是 `LocalizationObservation + RetrievalSeedSpan`，不是 verified anchor；只有该 seed 通过来源、时间线、coverage、状态和 embedding 契约门禁后，才允许进入 `expand_similar_occurrences`。

canonical facade 必须分为三个角色组：

```text
localization
verification
causal_evidence
```

旧工具可以作为内部 adapter，但 `get_evidence` 详情读取器和 `search_events` 普通事件查询器不能仅凭名字同时伪装成验证器和因果证据工具。

### 5.4 Embedding 决策

定位成功后，主模型只输出是否扩展以及使用哪些 seed 的结构化意图；原始查询文本不由模型在该阶段重写或回填，而是由服务端从 `QuerySnapshot.original_user_query_text` 注入：

```json
{
  "embedding_policy": "use_embedding",
  "reason": "multiple_seeds_and_duplicate_occurrences",
  "query_snapshot_id": "snapshot_...",
  "retrieval_seed_ids": ["seed_1", "seed_2"]
}
```

或：

```json
{
  "embedding_policy": "skip_embedding",
  "reason": "single_high_quality_seed"
}
```

服务端再依据 seed 质量、覆盖度、重复 occurrence 风险、问题复杂度、索引 readiness 和预算校验；必要时把 `skip_embedding` 改写为 `embedding_required`。实际扩展流程冻结为：

```text
LocalizationObservation
→ qualified RetrievalSeedSpan
→ frozen original Query query-to-candidate retrieval
→ Retrieval Seed seed-to-candidate retrieval
→ preserve two independent hit/rank lists
→ per-branch score calibration + relative-to-best dynamic eligibility
→ temporal clustering + duplicate/root-evidence folding
→ Family-aware Weighted RRF + capped seed_rank_vote
→ CandidateSpan
→ verify_candidate
```

其中原始 Query 必须始终参与被启用的 query 通道；query rewrite、视觉描述或同义词只能作为带独立 rank 的附加通道，不能覆盖、替换或伪装成原始 Query。每个 seed 优先复用当前 `base_index_revision` 中覆盖其 evidence span、且 `encoder_role=evidence|retrieval_seed` 契约允许的 embedding；没有可复用记录时，只能调用版本化 `SeedEncoder`，并保存完整 `ExpansionEmbeddingContext`，禁止把 seed 送入不兼容的文本 QueryEncoder。

每个兼容通道必须分别保存 query-to-candidate 与 seed-to-candidate 的 `raw_score/rank`。Query、Seed、Candidate 只有在模型版本、维度、归一化、metric、`similarity_contract_id` 和冻结 `index_generation` 全部兼容时才允许计算相似度；不同空间只能做排名融合。不得直接相加 query cosine、seed cosine、BM25 或小模型分数。

时间聚类和根证据折叠先把密集重复帧归入 occurrence 组，再计算检索排序。原始 Query 候选始终保留；seed 错误、seed 分支超时或部分失败不得删除 query 候选。多个 seed 对同一 occurrence 只取最大受限贡献，`seed_rank_vote` 受低于 query 主干的总上限约束，不能通过 seed 数量累加刷票。Seed 只改变候选排序，不增加独立证据数、事件置信度或因果等级。

embedding 工具只返回：

```text
CandidateSpan
  - occurrence_cluster
  - query_raw_scores / query_calibrated_scores / query_ranks / query_channel_votes
  - seed_raw_scores / seed_calibrated_scores / seed_ranks / seed_channel_votes
  - branch_best_scores / branch_dynamic_thresholds / eligibility_refs
  - query_fusion_score / seed_rank_vote / retrieval_score
  - adaptive_candidate_policy_id / qualified_count / truncation_status
  - duplicate_group
  - coverage
  - provenance
```

不得返回 `confirmed`、`excluded`、`causal_edge` 或“未发生”。没有合格 `RetrievalSeedSpan` 时不得调用 `expand_similar_occurrences`；已有合格 seed 但扩展不可用时，保留初定位 seed 进入验证，或按覆盖状态返回 unresolved，不能把“未扩展”解释为“没有 occurrence”。

有效决策必须持久化为：

```text
EmbeddingDecision
  - requested_policy: use_embedding | skip_embedding
  - effective_policy: use_embedding | skip_embedding | embedding_required | unavailable
  - reason_code
  - query_snapshot_id / original_query_digest
  - retrieval_seed_ids / seed_quality / seed_coverage
  - duplicate_occurrence_risk / question_complexity
  - base_index_revision / index_manifest_ids
  - query_encoder_id/version / seed_encoder_id/version
  - similarity_contract_ids / vector_index_generations
  - query_branch_status / seed_branch_status
  - adaptive_candidate_policy_id / score_calibration_ids
  - retrieval_probe_limits / relative_score_ratios / absolute_score_floors
  - branch_best_scores / branch_dynamic_thresholds / qualified_counts
  - verification_candidate_cap / candidate_truncation_status
  - budget_before / estimated_cost / decided_by_model_version
```

策略判定：

| 条件 | 有效决策 |
|---|---|
| 单一高质量 seed、主体清晰、覆盖完整、无重复 occurrence 风险 | 允许 `skip_embedding`，直接验证 seed |
| 多个近似 seed、低覆盖、事件可能重复出现、需跨模态补召回 | 强制或接受 `use_embedding` |
| 模型请求 embedding 但没有合格 seed | 拒绝为 `embedding_before_localization`；不得调用 handler |
| 原始 Query 与 Seed/Candidate 契约不兼容 | 兼容分支失败关闭；不得静默截断、换模型或跨 generation 比较 |
| 向量索引/provider 不可用 | 标记 `unavailable/degraded_retrieval`，继续验证现有 seed 或 unresolved |
| 预算不足 | 不静默扩预算；记录截断并按已有候选验证或 unresolved |

模型拥有“是否值得扩展”的提议权，但没有绕过 localization、verification、coverage、
revision 或 budget 门禁的决定权。

#### 5.4.1 相对最佳分的动态候选策略

固定 Top-K 不再承担“结果是否相关”的语义。每个 Query 分支、每个合格 Seed 分支及其每个
兼容模态通道，先按可信策略给出的 `retrieval_probe_initial` 执行首轮有界 ANN，再由
`similarity_contract_id` 对原始 similarity/distance 做单调校准，得到 `[0,1]` 范围内
“越大越相似”的 `calibrated_score`。不同分支、模型或模态必须分别计算，不能共享最高分或
直接比较原始分数。

对任一分支 `b`：

```text
best_score_b = max(calibrated_score_i)

if best_score_b < absolute_score_floor_b:
    eligible_b = empty
else:
    dynamic_threshold_b = max(
        absolute_score_floor_b,
        best_score_b * relative_score_ratio_b
    )
    eligible_b = {
        hit_i | calibrated_score_i >= dynamic_threshold_b
    }
```

`relative_score_ratio_b` 必须位于 `(0,1]`，并与 `absolute_score_floor_b`、校准器版本一起由
版本化 `AdaptiveCandidatePolicy` 按模型、通道和 `similarity_contract_id` 配置；模型不得在
单次工具调用中自由填写这些数值。绝对下限用于阻止“最高分本身很低，但乘系数后仍把整批
噪声选入”的情况。若最高分低于绝对下限，该分支必须产生零合格候选，禁止强制补足固定 K。

```text
AdaptiveCandidatePolicy
  - policy_id / policy_version
  - similarity_contract_id / score_calibration_id
  - retrieval_probe_initial
  - retrieval_probe_max
  - probe_growth_factor
  - relative_score_ratio
  - absolute_score_floor
  - branch_candidate_cap
  - verification_candidate_cap
  - stable_tie_break_rule
```

首轮召回的末位 `calibrated_score` 如果仍达到 `dynamic_threshold`，说明阈值范围可能延伸到
当前窗口之外。服务端必须按 `probe_growth_factor` 继续分页/扩大 probe，直到末位分数低于
阈值、索引结果耗尽，或达到 `retrieval_probe_max`/预算上限。若达到硬上限时末位仍合格，
必须标记 `probe_truncated=true` 和 `qualified_range_incomplete`，不得宣称已经找到该阈值内的
全部 occurrence。

校准器缺失、版本不匹配、返回非有限值或不能把当前 metric 转换为统一“越大越相似”语义时，
对应分支必须标记 `score_calibration_unavailable|invalid` 并失败关闭；禁止直接对原始 cosine、
内积或 L2 distance 使用 `best_score * ratio`。如果所有分支都不可校准，结果是技术性
`unresolved/degraded_retrieval`，不是“没有相关 occurrence”。

所有达到动态阈值的命中在语义上都属于合格候选；`branch_candidate_cap` 和最终
`verification_candidate_cap`（即 `K_cap`）只控制延迟、预算与并发。超过上限时按冻结排序和
稳定 tie-break 截断，并保存 `qualified_but_not_scheduled`、截断原因和 coverage 影响；不得把
未验证部分解释为不存在。各分支合格命中合并后，仍须经过时间聚类、根证据折叠、排名融合
和 `verify_candidate`。

因此：`K_probe` 是带初始值和硬上限的预召回窗口，动态阈值决定实际合格集合，`K_cap` 是
验证资源上限；三者不得合并为一个固定 `top_k` 参数。

### 5.5 动态合格候选验证、唯一 fallback 与边界修正

`verify_candidate` 必须输出 `VerificationAggregate`：

```text
candidate_id
event_status: confirmed | excluded | unresolved
field_results
required_validators
conflicts
evidence_refs
```

只有必需验证器全部通过、关键字段实际覆盖完整且无关键冲突，才生成 `selected_anchor`。

验证规则：

- 候选按冻结排名顺序逐个确认，最多 `anchor_verify_limit` 个；第一名被拒绝时继续下一名，
  但不得把动态阈值外结果补入验证队列。
- “localizer 没有合格候选”和“主动态合格候选集全部未确认”共享
  `query_only_fallback_used=false` 这一额度。fallback 只运行一次有界事件/关键词定位，使用
  其版本化候选策略产生动态合格候选，并受 `fallback_candidate_cap` 与
  `fallback_anchor_verify_limit` 约束。
- fallback 不重置主验证次数，总次数受 `max_total_anchor_verifications` 限制。
- fallback 仍失败时返回 `unresolved/localization_unavailable` 与 coverage gap，禁止全视频
  VLM 扫描或任意选择排名第一的候选。
- `temporal_localization` 问题不提交单一 selected anchor，而是返回全部已确认 occurrence。
  因果问题若存在多个已确认 occurrence 且用户没有给出主体、序号或时间限定，不能仅凭
  retrieval rank 假定用户指排名第一的 occurrence；预算允许时分别建立 anchor branch，否则返回明确的
  disambiguation/limitations，并列出可选全局时间区间。

Verifier 与 BoundaryRefiner 必须严格分权：

```text
VerificationAggregate
  允许写：event_status、event_type、subject/object、field_results、conflicts、evidence_refs
  禁止写：start_ms、end_ms、time_precision、causal_relation

BoundaryRefinementResult
  允许写：original/refined start_ms/end_ms、boundary_status、time_precision、evidence_refs
  禁止写：event_type、subject/object、event_status、identity、causal_relation
```

`refine_span_boundary` 只在问题请求精确时间，或关键 before/after 关系依赖更高时间精度
时运行。边界修正失败不撤销已确认事件，只保留 coarse 范围并阻止精确时间或依赖该精度
的因果声明。批次 schema 校验失败时整批回退原边界，不允许部分生效。

### 5.6 按 question_kind 的时间检索、因果证据和充分性

`retrieve_causal_evidence` 必须围绕 selected anchor 检索：

| `question_kind` | 必需搜索顺序 | 约束 |
|---|---|---|
| `general` | 不进入本因果流程 | 交给现有 non-causal QA |
| `temporal_localization` | target | 只定位目标范围 |
| `cause` | before → target → after | after 可提供后续旁白，但后续结果不能倒置为原因 |
| `purpose` | target → after → before | 明确陈述优先；不得仅凭动作猜测目的 |
| `result` | after → target → before | 先找结果，再回到目标与条件 |
| `identity` | target → after → before | 主体连续性与后续明确线索优先 |
| `counterfactual` | target → before → after | 先建立实际事件与机制；无识别条件时禁止确定性反事实 |
| `hidden_intent` | target → before → after | 只报告可观察事实/引文；media injection 永远禁止 |

每个方向分别保存实际搜索原子区间、gap、模态 coverage、扩展轮次和停止原因。只有
`searched_complete` 且 gap 为空的区间才能支持否定；`not_indexed`、`partial`、
`provider_unavailable`、`budget_exhausted` 或 `degraded_retrieval` 只能形成 evidence gap。

并输出 `CausalEvidencePacket`：

```text
target_occurrence
candidate_causes
temporal_edges
mechanism_evidence
audio_visual_alignment
alternative_explanations
missing_evidence
provenance
```

`SufficiencyPolicy` 代码检查：

- selected anchor 是否有效；
- before/target/after 是否覆盖；
- 关键字段是否有独立根证据；
- 是否存在冲突或未解决的关键验证器；
- 因果等级与措辞是否匹配；
- 引用是否可回溯到真实 PTS、证据 ID、revision 和模型版本。

不满足时返回 `unresolved` 或 `answered_with_limitations`，不能让模型以常识补全原因。

### 5.7 最终回答格式

```json
{
  "answer_status": "answered | answered_with_limitations | unresolved",
  "claim_type": "reported | observed_mechanism | inferred_explanation",
  "answer": "……",
  "selected_anchor": {"start_ms": 193000, "end_ms": 196000},
  "evidence": ["evidence_id_1", "evidence_id_2"],
  "causal_level": "L1 | L2 | L3 | L4",
  "uncertainties": [],
  "causal_trace_id": "..."
}
```

只有 `answer_status=answered` 且 `causal_level` 允许时，才使用确定性“因为”措辞；只有时间先后时，必须降级为“在……之前/之后观察到”。

## 6. Canonical causal 工具与真实工具池计划

### 6.1 目标注册表

生产工具注册表最终必须包含以下高层 facade：

```text
locate_video_candidates
search_video_embeddings
expand_similar_occurrences
verify_video_candidate
refine_span_boundary
retrieve_causal_evidence
search_temporal_evidence
check_causal_sufficiency
```

为兼容用户给出的 ReAct 轨迹，prompt/trace 可以显示简短动作名，但 registry、权限和审计
必须解析到唯一 canonical name：

| 轨迹动作/alias | Canonical tool 或代码动作 |
|---|---|
| `locate_with_small_model`、`locate_candidate` | `locate_video_candidates` |
| `search_video_embeddings` | `search_video_embeddings` |
| `expand_similar_occurrences` | `expand_similar_occurrences` |
| `verify_candidate` | `verify_video_candidate` |
| `refine_span_boundary` | `refine_span_boundary` |
| `retrieve_causal_evidence` | `retrieve_causal_evidence` |
| `final_answer` | 非工具；仅映射到通过门禁后的 `answer_compose` 代码动作 |

alias 不能拥有比 canonical tool 更宽的 phase、ACL、预算或输出字段；未知 alias 失败关闭。

它们不是第二个 Agent，而是统一契约的 Tool。每个 facade 内部可以组合底层 provider，但只返回对应角色的数据。`locate_video_candidates`、`search_video_embeddings`、`expand_similar_occurrences`、
`verify_video_candidate` 和 `retrieve_causal_evidence` 可以在相应 phase 暴露给主模型；
`query_only_anchor_fallback`、`refine_span_boundary` 的是否执行、
`check_causal_sufficiency` 与 `before_final_answer` 由代码控制，模型不能用自然语言跳过。

### 6.2 能力门禁

因果任务在经过 `allowed_tools`、deny rules、ACL 和 provider health 过滤后，必须检查：

```text
至少一个 localization role
至少一个 verification role
至少一个 causal_evidence role
```

缺失时返回 `causal_capability_unavailable`，并列出缺失 role；不能自动放宽 allowlist，也不能把缺失解释为事件不存在。

`filter_tools_for_intent()` 的 causal 分支必须额外保留三类 role 的依赖；普通问答、旧 VLM review 和子 Agent 继续使用原有过滤规则。

### 6.3 最小 facade 内部映射

| Facade | 可复用底层能力 | 不得写入 |
|---|---|---|
| `locate_video_candidates` | 动作、任务、检测、跟踪、OCR、ASR、声音 | confirmed、causal edge |
| `search_video_embeddings` | 纯 text/visual/frame-visual 召回、时间与 scope 过滤 | confirmed、occurrence、答案、因果关系 |
| `expand_similar_occurrences` | 迁入的 XiHeRAG 向量算法、冻结原始 Query + 合格 Retrieval Seed 双路召回、时间聚类、根证据折叠和受上限排名融合 | verified、selected anchor |
| `verify_video_candidate` | VLM/事故/跟踪连续性/字段验证 | 因果关系、精确边界语义 |
| `refine_span_boundary` | 状态变化、ASR/OCR 边界、镜头边界、专用时间模型 | 事件标签、身份、验证状态、因果关系 |
| `retrieve_causal_evidence` | 时间扩窗、ASR/声音/视觉/事件图 | final answer、sufficiency decision |
| `check_causal_sufficiency` | 确定性证据集合和冲突检查 | 新召回、新事实 |

底层定位工具必须通过 adapter 保留自身专业能力和原始 provenance：动作识别、任务/活动
识别、人物/对象检测与跟踪、OCR、ASR/说话人、声音事件可以并行提供
`LocalizationObservation`，但 facade 只负责规范化、RRF、语义兼容 NMS 和稳定 tie-break，
不能把模型原始分数直接相加，也不能把任一 locator 结果直接升级为 confirmed。

### 6.4 XiHeRAG 向量能力的独立服务和工具契约

禁止把 XiHeRAG 完整 `RetrievalService.query()` 迁入主 Agent，因为它同时包含路由、召回、
VLM 验证和答案生成。目标边界是无答案权的 `EmbeddingRetrievalService`：

```text
EmbeddingRetrievalService
  - embed_original_query(query_snapshot, channel_contract)
  - resolve_seed_embeddings(retrieval_seed_spans, channel_contract)
  - search_query_channels(scope, query_embeddings, filters)
  - search_seed_channels(scope, seed_embeddings, filters)
  - cluster_and_fuse_occurrences(query_hits, seed_hits, fusion_profile)
```

`search_video_embeddings` 是通用纯检索工具；`expand_similar_occurrences` 是因果
`embedding_decision` 阶段使用的原始 Query + Retrieval Seed 受限扩展工具。因果或动作
localization-first 路径没有合格 seed 时，`expand_similar_occurrences` 的 handler 调用次数
必须为 0；不能改用 selected anchor、rewrite 或任意相似帧充当 seed。模型只提交 seed 引用
和检索意图，以下 `original_query`、scope 与索引字段由可信服务端注入：

```json
{
  "video_id": "video_123",
  "query_snapshot_id": "snapshot_...",
  "original_query": {
    "text": "车辆突然停车",
    "digest": "sha256:...",
    "source": "QuerySnapshot.original_user_query_text"
  },
  "retrieval_seeds": [{
    "retrieval_seed_id": "seed_1",
    "start_ms": 192000,
    "end_ms": 198000,
    "boundary_precision": "coarse",
    "evidence_refs": ["frame_...", "clip_..."]
  }],
  "modalities": ["frame_visual", "text"],
  "time_scope": {"start_ms": 0, "end_ms": 900000},
  "adaptive_candidate_policy_id": "adaptive_relative_to_best_v1"
}
```

`tenant_id/organization_id/ACL/allowed_video_ids/revision_id/timeline_version/index_generation`
必须从可信 `ToolUseContext + QuerySnapshot` 注入，不能相信模型输入。`K_probe` 的初始值/
硬上限/扩展倍率、校准器、
`relative_score_ratio`、`absolute_score_floor`、分支候选上限和 `K_cap` 也必须由服务端根据
`adaptive_candidate_policy_id + similarity_contract_id + budget snapshot` 注入，模型不能提交
任意 `top_k/min_score` 覆盖策略。输出只允许候选：

```json
{
  "candidates": [{
    "candidate_id": "cand_...",
    "video_id": "video_123",
    "segment_id": "segment_...",
    "frame_id": "frame_...",
    "global_start_ms": 193000,
    "global_end_ms": 196000,
    "channel": "frame_visual",
    "query_raw_scores": {"frame_visual": 0.82},
    "query_calibrated_scores": {"frame_visual": 0.88},
    "query_ranks": {"frame_visual": 2},
    "seed_raw_scores": {"seed_1:frame_visual": 0.79},
    "seed_calibrated_scores": {"seed_1:frame_visual": 0.84},
    "seed_ranks": {"seed_1:frame_visual": 1},
    "branch_best_scores": {"query:frame_visual": 0.91, "seed_1:frame_visual": 0.90},
    "branch_dynamic_thresholds": {"query:frame_visual": 0.82, "seed_1:frame_visual": 0.81},
    "eligibility_refs": ["query:frame_visual", "seed_1:frame_visual"],
    "query_channel_votes": {"frame_visual": 0.0161},
    "seed_channel_votes": {"seed_1:frame_visual": 0.0082},
    "query_fusion_score": 0.0317,
    "seed_rank_vote": 0.0082,
    "retrieval_score": 0.0399,
    "root_evidence_family_ids": ["root_..."],
    "encoder_id": "clip_...",
    "encoder_version": "...",
    "vector_dimension": 768,
    "normalization": "l2",
    "similarity_contract_id": "clip_query_seed_evidence_cosine_v1",
    "index_generation": "...",
    "sampling_profile_hash": "...",
    "timeline_version": "...",
    "coverage_status": "searched_complete"
  }],
  "candidate_selection": {
    "adaptive_candidate_policy_id": "adaptive_relative_to_best_v1",
    "probe_count": 20,
    "probe_truncated": false,
    "qualified_count": 7,
    "scheduled_for_verification_count": 7,
    "candidate_truncation_status": "not_truncated"
  },
  "gap_ranges": [],
  "degradation_status": null
}
```

工具内部的确定性顺序为：校验 seed → 从 QuerySnapshot 读取冻结原始 Query → 分别编码
Query/Seed → 按各分支初始 `K_probe` 向 Milvus 发起 scoped ANN → 独立保存 raw score/rank →
按 similarity contract 校准分数 → 各分支计算 `best_score`、绝对下限和相对最佳分动态阈值 →
必要时扩展 probe，直至越过阈值或到达硬上限 → 保留全部已发现的阈值内命中并应用资源 cap →
时间聚类和重复帧/根证据折叠 → Query 主干
Family-aware Weighted RRF → 计算受上限 `seed_rank_vote` → 输出 CandidateSpan。rewrite 只允许
形成附加 query variant 排名，不能覆盖原始 Query 排名。

Seed 优先解析为当前 `base_index_revision` 中覆盖该 span 的现有 evidence embedding；只有
`similarity_contract_id` 明确允许时才使用专用 SeedEncoder 生成临时向量。Query、Seed 与
Candidate 的模型版本、维度、归一化、metric、角色配对和 `index_generation` 任一不一致都
必须失败，禁止静默截断、按 `min(dimension)` 计算或把同维不同模型视为同一空间。

ANN 必须在候选生成前应用租户/组织/视频/revision/timeline/channel/model/contract/generation/
status 过滤或使用等价隔离 collection/partition，不能在全局召回后仅靠末端过滤掩盖召回
损失。Seed 分支失败不得删除 Query 分支候选；多个 seed 对同一 occurrence 取最大受限票，
不求和。任何候选都必须继续经过 `verify_video_candidate`，不能直接创建
`ActionObservation/EventOccurrence`、升级为事实或作为因果证据。

## 7. 数据契约与版本

所有在线/离线对象都绑定：

```text
video_id
media_fingerprint
timeline_version
revision_id
base_index_revision
source_tool_call_id
provenance
```

核心对象：

```text
OriginalVideo
OriginalVideoRevision
ProcessingPolicySnapshot
FrameSamplingProfile
ScanManifest
SegmentPlan
ProcessingShard
AnalysisWindow
AnalysisWindowMapping
PhysicalSegment
OriginalPtsMapping
FrameSelection
EvidenceSpan
EmbeddingRecord
QuerySnapshot
QueryEvidenceOverlay
LocalizationObservation
ActionObservation
ActionMergeProfile
OccurrenceClusterDecision
RetrievalSeedSpan
CandidateSpan
EmbeddingDecision
AdaptiveCandidatePolicy
VerificationAggregate
SelectedAnchorSpan
BoundaryRefinementResult
CanonicalEvent
EventOccurrence
DisplayClip
CausalEvidencePacket
SufficiencyDecision
QueryTrace
```

### 7.1 CanonicalEvent 与 EventOccurrence

`CanonicalEvent` 是 revision 级的语义事件定义；`EventOccurrence` 是该事件在当前媒体中的
一次具体呈现。相同事件被回放、闪回或重复剪辑时必须产生不同 occurrence：

```text
CanonicalEvent
  - canonical_event_id / event_type / participants / attributes
  - semantic_version / source_evidence_refs / revision_id

EventOccurrence
  - occurrence_id / canonical_event_id / media_span_id
  - media_start_ms / media_end_ms
  - event_time_start / event_time_end / event_time_precision（可空的版本化映射快照）
  - order_constraints / time_source / time_confidence
  - is_replay / source_fragment_refs / source_evidence_refs
  - media_fingerprint / timeline_version / revision_id
```

因果图可以在 canonical event 层建立关系，但任何用户可见引用必须通过 occurrence 回到
具体媒体 PTS。`CanonicalEvent` 是事件时间的权威；occurrence 上的 event_time 字段只为
冻结 revision/replay 保存当时使用的映射快照，不能独立覆盖 canonical event。事件真实
时间为 unknown 时，不能用媒体播放顺序验证关键因果边。

### 7.2 QuerySnapshot 与 QueryEvidenceOverlay

查询开始时冻结：

```text
QuerySnapshot
  - run_id / video_id / media_fingerprint / timeline_version
  - original_user_query_text / original_user_query_digest
  - optional_query_rewrites（只作为附加通道，不能替代原始 Query）
  - base_index_revision / index_generations
  - policy_version / retrieval_profile_version / adaptive_candidate_policy_id/version
  - sufficiency_policy_version
  - main_model_id / main_model_version / allowed_tools_digest
  - deadline / budget / created_at
```

查询内在线优先级推理只能追加到当前 `QueryEvidenceOverlay`。overlay 由
`run_id + overlay_sequence` 隔离，只对该查询可见；不能修改固定基线排名、index manifest
或其他查询的候选。后台增强发布的新 revision 不得静默混入当前 snapshot。

### 7.3 PostgreSQL 元数据权威、Milvus 向量权威与可见性

生产环境使用三类独立权威：PostgreSQL 保存 canonical evidence、逻辑向量记录、索引清单、版本、状态和血缘；Milvus 保存实际浮点向量、ANN 索引和召回前置过滤字段；对象存储保存媒体与证据文件。`VectorStore` 只是访问端口，不能模糊三者职责，也不能把某个本地实现提升为生产权威。

PostgreSQL 至少定义以下表：

```text
video_jobs / processing_policy_snapshots / scan_manifests
processing_shards / temporal_segments / analysis_window_mappings
frame_selections / evidence_spans / index_coverages
embedding_records / vector_index_entries / index_manifests / base_index_revisions
query_snapshots / query_evidence_overlays
adaptive_candidate_policies / anchor_candidates / embedding_decisions
verification_aggregates / boundary_refinements
canonical_events / event_occurrences / causal_evidence_packets
agent_runs / agent_steps / tool_calls / observation_artifacts / query_trace_events
resource_leases
```

`EmbeddingRecord`/`embedding_records` 保存逻辑身份和编码契约，不保存向量载荷：

| 字段 | 约束 |
|---|---|
| `embedding_id` | 全局唯一且不可变；不能只由 segment ID 构造而遗漏 tenant/revision/generation |
| `tenant_id/organization_id/video_id/revision_id/timeline_version` | 与 canonical evidence 和 ACL scope 一致 |
| `evidence_id/source_ref/source_digest` | evidence 向量必须指向 canonical evidence；查询期临时 Query/Seed 上下文使用冻结 query/seed ref 和不可变输入摘要 |
| `channel/input_modality/encoder_role` | 明确 text/visual/frame_visual 等通道以及 evidence/query/retrieval_seed 角色 |
| `model_id/model_version/dimension/normalization` | 编码空间的完整身份；维度相同不代表空间兼容 |
| `similarity_contract_id/metric` | 冻结允许的角色配对、预处理和分数语义 |
| `index_generation/base_index_revision` | 指向构建代次和发布快照；未发布 generation 不对在线查询可见 |
| `vector_index_entry_id/status/provenance/created_at` | 指向物理向量映射并记录 pending/ready/stale/invalid 等状态 |

禁止在 `embedding_records` 或其他 PostgreSQL 表中增加 `float[]`、`vector`、JSON/BYTEA embedding payload；允许保存维度、范数/校验摘要等完整性元数据，但实际浮点数组只能存在 Milvus。

在线 Query/Seed 向量默认是请求内临时值，不要求持久化；一旦为了缓存、回放或审计而持久化实际浮点载荷，也只能写入带 TTL 和查询隔离 scope 的 Milvus generation，PostgreSQL 仍只保存逻辑记录与引用。

`vector_index_entries` 是 `embedding_id` 到 Milvus 物理地址的映射，至少保存：

```text
vector_index_entry_id / embedding_id
milvus_database / collection_name / partition_name / primary_key
index_generation / schema_version / vector_field_name
filter_scope_digest / vector_checksum / write_status / written_at
```

该表不得复制向量 payload。每条 ready `EmbeddingRecord` 必须恰好解析到一个同 generation 的 ready Milvus 主键；Milvus 孤儿向量、缺失向量或重复映射都会使 manifest readiness 失败。

`index_manifests` 是 generation 级完整性清单，至少保存：

```text
manifest_id / channel / index_generation
milvus_database / collection_name / partition_names
schema_version / vector_field_name / filter_fields_digest
model_id / model_version / dimension / normalization
similarity_contract_id / metric / ann_index_type / ann_params
expected_row_count / actual_row_count / content_digest
build_status / load_status / readiness_status / publish_status
created_at / validated_at / published_at
```

Milvus collection/partition 必须保存实际 `FLOAT_VECTOR` 以及 tenant、organization、video、revision、timeline、channel、model、contract、generation、status 等可用于候选生成前过滤的标量字段。collection 存在、单条 `exists()` 命中或 segment 状态为 ready 都不能替代 manifest 完整性校验。

`base_index_revisions` 保存不可变的 `base_index_revision`、required manifest ID 集、canonical evidence revision、coverage digest、发布状态和 CAS predecessor。只有 PostgreSQL 清单与 Milvus generation 在行数、模型、维度、归一化、metric、schema、过滤字段、checksum 和可查询性上完全一致时，才能把新 revision 从 `staged` 原子切换为 `active`；失败时继续服务旧 active revision，禁止暴露部分 generation。

其他关键约束：

- stage 幂等键：`video_id + media_fingerprint + processing_shard_id + stage_name + model_version + config_digest`。
- 帧唯一键：`video_id + revision_id + pts + strategy_version + frame_source`。
- embedding 唯一键至少绑定 `tenant_id + evidence_id + channel + model_id + model_version + similarity_contract_id + index_generation`；新 generation 追加新记录，不覆盖旧 generation。
- coverage 保存原子区间与 gap，不只保存一个布尔 complete。
- vector entry 必须引用 canonical `evidence_id/source_digest`；删除、后端切换或重建后来源映射必须等价，旧 generation 标记 stale 后按引用计数/保留策略清理。
- manifest、`base_index_revision` 和 overlay 发布使用 PostgreSQL 事务/CAS；部分 Milvus 写入或未 load 的 ANN index 不得激活。
- canonical producer 成功后，Milvus 投影失败只进入 `projection_pending/failed_retryable`，不得删除 canonical evidence，也不得降级把向量写回 PostgreSQL/SQLite。
- 所有范围表按 `(video_id, revision_id, start_ms, end_ms)` 建索引；所有运行事件按 `(run_id, sequence_no)` 唯一且单调。

### 7.4 状态词汇与非法语义转换

实施时至少保留以下互不替代的状态：

```text
pending / running / succeeded
provider_unavailable / failed_retryable / failed_terminal
stale / projection_pending
searched_complete / not_indexed / partial / degraded_retrieval
agent_model_unavailable / budget_exhausted / deadline_exceeded
invalid / unresolved / cancelled / orphaned
```

`provider_unavailable`、`not_indexed`、`partial`、`budget_exhausted`、`invalid`、`stale`、
`orphaned` 均不得转换为 `event_absent`。否定结论只允许在 existence/exhaustive 模式下，
针对 coverage 完整、验证正常且明确 `searched_complete` 的实际子区间产生。

### 7.5 确定性 replay 协议

ReplayEngine 按 `sequence_no` 重放已持久化的模型决策、phase transition、工具终态与
Observation；重算 RRF/NMS、embedding effective policy、分支分数校准、相对最佳分动态阈值、
probe 扩展与候选截断、搜索计划、
VerificationAggregate、BoundaryRefinementResult、packet、SufficiencyDecision 和 AnswerPlan。

- replay 不调用 provider，不读取最新全局配置，不选择新 revision。
- artifact 通过 digest 校验；缺失或损坏时返回 `replay_input_missing`，不能猜测结果。
- orphaned 调用不产生成功 Observation；重执行使用新 attempt/new run。
- replay 的 selected anchor、allowed claim IDs、answer status 和 stop reason 必须与原运行
  一致；不一致时发布门禁失败。

版本规则：

- 策略参数变化必须生成新 strategy version；
- ScanManifest 与 source checksum 不匹配时不可复用；
- index generation 与 query encoder 不兼容时拒绝检索；
- 后台新 revision 不得混入已冻结查询；
- provenance 只追加、不覆盖；
- 大结果保存 artifact，模型只看到有界摘要。

补充冻结规则：新 revision 只追加、不覆盖旧记录；受影响旧记录标记 `stale`。任一对象无法解析到当前 `OriginalVideo + timeline_version` 时，不得进入聚类、验证、因果图或答案。

### 7.6 对象层级与权威性

```text
OriginalVideo                         # 唯一媒体与原始 PTS 权威
  └─ SegmentPlan                     # 虚拟处理计划
      └─ ProcessingShard             # 并发与检查点单元，无语义
          └─ AnalysisWindow          # 允许上下文重叠的模型输入范围
              └─ ActionObservation   # 原始模型观察，不是事实

CandidateSpan / ResultCluster         # 查询级召回和排序对象，不是事实
VerificationAggregate                 # 事实、主体、客体确认结果
BoundaryRefinementResult              # 时间边界修正结果
EventOccurrence                       # 媒体中的一次事件呈现；回答和因果锚点
CanonicalEvent                        # 真实或叙事事件，可对应多个媒体 occurrence
CausalEvidencePacket                  # before/target/after 因果证据包
SufficiencyDecision                   # 代码持有的最终回答门禁
```

`CandidateSpan/ResultCluster` 与 `ActionObservation` 可以共同形成验证候选，但二者都不能直接成为用户答案。用户问“动作发生在什么时候”时，答案只能读取 `EventOccurrence`；用户问原因时，`selected_anchor` 必须引用已确认 occurrence，而不是 processing shard、粗 seed 或 embedding 命中。

### 7.7 `ActionObservation` 完整契约

`ActionObservation` 保存动作、任务、状态或交互模型的原始观察。聚类后仍永久保留，不能被 occurrence 覆盖或删除。

| 字段 | 类型 | 规则 |
|---|---|---|
| `observation_id` | string | 全局唯一、不可变 |
| `video_id` | string | 必须属于当前 `OriginalVideo` |
| `processing_shard_id` | string | 产生该观察的处理单元 |
| `analysis_window_id` | string | 实际模型输入窗口，可跨 shard 上下文 |
| `physical_segment_id` | string/null | 仅在模型读取物理片段时填写 |
| `action_type` | string | 模型原始动作标签 |
| `normalized_action_type` | string | 经版本化 taxonomy 规范后的动作类型 |
| `action_phase` | enum | `onset/ongoing/offset/terminal/opposite/unknown` |
| `subject_refs` | json | 人物、车辆或对象的规范实体/轨迹引用 |
| `object_refs` | json | 被作用对象引用，可为空 |
| `local_start_ms/local_end_ms` | integer | 相对 AnalysisWindow/PhysicalSegment 的半开区间 |
| `global_start_ms/global_end_ms` | integer | 映射到原视频 PTS 的半开区间 |
| `requested_start_ms/requested_end_ms` | integer | 生成该输入时的请求切点 |
| `actual_first_pts_ms/actual_last_pts_ms` | integer/null | 实际可解码首尾 PTS；虚拟窗口可为空 |
| `timeline_origin_ms` | integer | 局部零点映射到原视频的实际起点 |
| `source_timebase` | string | 原流 timebase |
| `timestamp_mapping_version` | string | 时间转换规则版本 |
| `confidence` | float/null | 模型观察置信度，不是事实或因果概率 |
| `boundary_precision` | enum | `coarse/refined/exact`；localizer 输出固定为 `coarse` |
| `source_model/model_version` | string | 真实产出模型和版本 |
| `evidence_refs` | json | 帧、clip、轨迹、音频、OCR/ASR 等来源 |
| `root_evidence_family_ids` | json | 同源证据去重使用 |
| `timeline_version` | string | 必须与当前处理 revision 一致 |
| `source_checksum` | string | 防止同 video_id 不同文件混用 |
| `status` | enum | `observed/unresolved/stale/invalid`；`excluded/confirmed` 只属于后续 VerificationAggregate |
| `visibility_scope` | enum | `base_revision/query_overlay`；在线优先级分析默认只在当前 run 可见 |
| `run_id` | string/null | `query_overlay` 必填；base revision 可空 |
| `provenance` | json | stage、tool call、输入指纹、策略和重试信息 |

硬约束：

- `global_start_ms < global_end_ms`，且范围必须落在 `[0, OriginalVideo.duration_ms]`。
- localizer 的 `no_seed/reject` 不生成伪 `ActionObservation`；技术失败也不能生成 `excluded`。
- 一个观察只能属于一个 source revision，但历史和当前 occurrence revision 都可通过关系表引用它。
- 相同幂等键重试必须复用或幂等写入同一 observation，不得制造重复成员。
- 查询期 locator/provider 新产生的 observation 必须先写入 `QueryEvidenceOverlay`；它可形成
  当前 run 的 provisional/confirmed occurrence，但不能静默修改 active base revision。
  若要跨查询复用，必须经后台 promotion 生成新 processing revision 并通过 CAS 发布。

### 7.8 跨分片动作处理链

完整处理链固定为：

```text
ProcessingShard
→ 带上下文的 AnalysisWindow
→ 原始模型输出
→ ActionObservation
→ 原视频全局 PTS 映射
→ 同源/重叠窗口去重
→ occurrence 候选聚类
→ 主体、客体、轨迹与动作生命周期连续性判断
→ verify_candidate
→ refine_span_boundary（仅在需要精度时）
→ EventOccurrence
→ 用户答案或因果 selected anchor
```

执行规则：

1. `ProcessingShard` 按原视频全局时间连续铺满，互不重叠且无缺口。
2. `AnalysisWindow` 可在 shard 两侧扩展 2～5 秒，因此相邻 shard 的窗口可以重叠。
3. 模型先输出局部时间；时间映射层校验 PTS、timebase、checksum 和 mapping version 后才写全局时间。
4. 同一根证据、同一输入指纹或相邻重叠窗口产生的重复检测先折叠为重复组，但原始观察全部保留。
5. occurrence 聚类允许成员来自多个 shard 和 AnalysisWindow；shard ID 不参与事件拆分。
6. 聚类后先验证事实，再按问题或关键关系需要修正边界。验证器和边界工具禁止互相代替。
7. `EventOccurrence` 通过 `occurrence_members` 和 `supporting_evidence_ids` 回指所有原始观察和证据。
8. 聚合幂等键至少包含 `video_id + source_checksum + timeline_version + normalized_action_type + merge_profile_id/version + clustering_version + sorted(member_observation_ids)`；重试不得生成重复 occurrence。

### 7.9 连续动作与多次动作的确定性判定

对任意两个全局半开区间 A、B：

```text
tIoU(A, B) = duration(A ∩ B) / duration(A ∪ B)
containment(A, B) = duration(A ∩ B) / min(duration(A), duration(B))
gap(A, B) = 不相交时的最短距离；相交时为 0
```

#### 7.9.1 先做不可合并门禁

出现任一条件时不得自动合并：

- `video_id/source_checksum/timeline_version` 不同；
- 规范动作语义冲突，且不在版本化兼容映射中；
- `subject_refs` 明确指向不同主体；
- profile 要求客体连续但 `object_refs` 明确不同；
- 中间出现动作 `terminal`、相反状态或新一次 `onset`；
- 跨越镜头硬切、scene/semantic event 边界，且没有可靠实体/轨迹连续性证据；
- 合并后超过 `maximum_merged_duration_ms`；
- 已识别为回放、闪回或重复剪辑，且 profile 禁止将不同媒体 occurrence 合并；
- 任一成员为 `stale/invalid`；
- 主体关联无法判断且 profile 要求主体连续。

无法判断时标记 `unresolved`，不能为减少结果数量而强行合并。

#### 7.9.2 允许合并的正向信号

- 高 tIoU、动作一致、主体一致：合并。
- 粗窗口包含精细窗口：精细窗口决定候选核心边界，粗窗口保留为上下文成员。
- 小间隔相邻，主体/客体/轨迹连续，动作生命周期未结束且无硬切：允许合并。
- 跨 shard 边界但 AnalysisWindow 重叠并观察到同一动作连续状态：允许合并。
- 时间重合但语义冲突：不直接合并为单一事实；保留冲突并进入验证。
- 语义相同但时间明显分离：生成多个 occurrence，不因标签相同而合并。

#### 7.9.3 禁止简单连通分量

不能把满足任意局部重叠的窗口连边后直接取 connected component，否则连续滑窗会把多次动作桥接成一个超长事件。推荐流程：

1. 按 `global_start_ms/global_end_ms/observation_id` 稳定排序。
2. 在同一动作语义和主体候选桶内计算 pairwise feature：tIoU、containment、gap、语义、主体、客体、轨迹、硬切、scene、生命周期和 replay。
3. 使用 `complete-link` 或 medoid 聚类；新成员必须同时满足与组内所有成员的 hard gate，并满足与 medoid 的最低一致性。
4. 每个簇限制成员最远时间距离、最大合并持续时间和最低主体/语义一致性。
5. 若加入一个中间窗口会令首尾成员不兼容，必须拆簇，不能依赖“桥”合并。
6. medoid 由版本化加权距离最小的真实成员决定，不生成模型虚构的代表窗口。
7. 聚类结果进入验证前是 provisional；验证或边界结果变化时生成新 occurrence revision，旧 revision 标记 stale。

确定性加入判定必须等价于以下规则，不能由 Agent 临时改写：

```text
can_join(cluster C, observation o, profile P) =
  same source/timeline/action bucket
  AND no hard-negative gate(o, every member of C)
  AND union_duration(C, o) <= P.maximum_merged_duration_ms
  AND for every member m in C:
        tiou(o,m) >= P.minimum_tiou
        OR containment(o,m) >= P.minimum_containment
        OR (gap(o,m) <= P.max_gap_ms
            AND required subject/object/trajectory continuity passes
            AND lifecycle/hard-cut/scene/replay policy passes)
  AND representative_consistency(o, medoid(C)) >= P.minimum_medoid_consistency
```

若 `can_join` 对多个簇都为真，选择与 medoid 距离最小、随后按最早 start、cluster ID 的稳定
tie-break；若最佳与次佳差距低于 profile 的歧义门槛，则保持 `unresolved`，不得随机归簇。
所有 pairwise hard gate、正向分支、tie-break 和拒绝原因写入
`OccurrenceClusterDecision`，保证相同冻结输入和策略版本得到相同输出。

### 7.10 `ActionMergeProfile`

不同动作不得共用一个固定时间阈值。所有阈值是版本化配置，不得硬编码在 Agent prompt 中。

| 字段 | 说明 |
|---|---|
| `profile_id/version` | 唯一版本化配置 |
| `action_category` | 规范动作类别或类别族 |
| `max_gap_ms` | 允许的相邻间隔 |
| `minimum_tiou` | 高重合合并门槛 |
| `minimum_containment` | 粗细窗口包含门槛 |
| `maximum_merged_duration_ms` | 防止桥接的最大 occurrence 时长 |
| `subject_continuity_required` | 是否强制主体连续 |
| `object_continuity_policy` | `required/when_present/ignore` |
| `trajectory_continuity_threshold` | 轨迹连续门槛 |
| `minimum_medoid_consistency` | 新成员与真实 medoid 的最低一致性 |
| `ambiguity_margin` | 最佳与次佳簇差距低于该值时保持 unresolved |
| `hard_cut_policy` | `reject/require_continuity/allow` |
| `state_transition_policy` | onset/ongoing/offset/terminal/opposite 处理规则 |
| `replay_policy` | 媒体 occurrence 与 canonical event 的合并规则 |
| `required_verifier` | 事实验证 Profile |
| `boundary_refinement_profile` | 时间修正 Profile |
| `clustering_algorithm` | `complete_link` 或 `medoid_complete_link` |
| `profile_checksum` | 防止配置漂移 |

建议的 POC 起点如下，生产值必须通过冻结数据评测后发布：

| 动作类别 | 示例 | `max_gap_ms` | `minimum_tiou` | `maximum_merged_duration_ms` | 关键规则 |
|---|---|---:|---:|---:|---|
| 短时动作 | 跌倒、碰撞、急停 | 500 | 0.30 | 10,000 | 新 onset、terminal、硬切默认拆分；必须验证动作主体 |
| 持续动作 | 行走、奔跑、驾驶 | 1,500 | 0.20 | 120,000 | 允许滑窗相邻合并；要求轨迹和主体连续 |
| 长状态 | 停车、等待、排队 | 5,000 | 0.10 | 1,800,000 | 以状态转换终止；镜头切换需实体连续证据 |

这些数值只属于 `ActionMergeProfile` 的初始配置，Agent 只能读取 profile ID 和结构化决策结果，不能在自然语言推理中临时修改阈值。

### 7.11 验证与边界修正职责

| 能力 | 可以写入 | 明确禁止 |
|---|---|---|
| `verify_candidate` | 事件是否成立、动作类型、主体、客体、字段结果、支持/冲突证据、`confirmed/excluded/unresolved` | 修改 `start_ms/end_ms`、伪造精确时间、创建因果边 |
| `refine_span_boundary` | 原范围、修正后的 `start_ms/end_ms`、`boundary_precision`、时间证据、profile/model version | 修改动作类型、主体、客体、事实状态、因果关系 |

`verify_candidate` 的输出必须先聚合为 `VerificationAggregate`；只有全部适用 required verifier 通过、实际关键字段完整覆盖且无未解决关键冲突，候选才可确认。`refine_span_boundary` 默认只接受已确认候选。

边界修正失败时：

- 不撤销已经确认的动作事实；
- 保留粗时间范围和 `boundary_precision=coarse`；
- 普通存在性问题可以受限回答；
- 精确时间问题返回 `insufficient_evidence` 或“约在……”；
- 禁止伪造毫秒级精度；
- 禁止建立依赖该精度的关键 BEFORE/OVERLAPS/因果边。

### 7.12 `EventOccurrence` 与 `CanonicalEvent` 契约

`EventOccurrence` 是回答“视频中何时出现”和因果锚点选择的唯一事件单元。一个 occurrence 可以包含来自多个 processing shard 的观察。

| 字段 | 类型 | 规则 |
|---|---|---|
| `occurrence_id` | string | 同一逻辑媒体 occurrence 的稳定 ID |
| `occurrence_revision_id` | string | 每个 append-only revision 的全局唯一行 ID |
| `occurrence_revision` | integer | 同一 `occurrence_id` 下从 1 单调递增的不可变版本 |
| `canonical_event_id` | string/null | 对应真实或叙事事件；未知时可空 |
| `video_id` | string | 原视频 ID |
| `action_type` | string | 已规范且经验证的动作 |
| `subject_refs/object_refs` | json | 已确认或明确披露未决的实体引用 |
| `start_ms/end_ms` | integer | 原视频全局半开区间 |
| `member_observation_ids` | json | 有序成员摘要；关系权威在 `occurrence_members` |
| `supporting_evidence_ids` | json | fresh、可读取的支持证据 |
| `contradicting_evidence_ids` | json | 冲突或反证 |
| `verification_aggregate_id` | string | 事实确认依据 |
| `boundary_refinement_result_id` | string/null | 时间修正依据 |
| `boundary_source` | string | `state_transition/asr/ocr/shot/weighted_medoid/window_merge/refiner` |
| `boundary_precision` | enum | `coarse/refined/exact` |
| `verification_status` | enum | `candidate/confirmed/excluded/unresolved` |
| `confidence` | float/null | 独立 event confidence，不是 retrieval/causal probability |
| `is_replay` | boolean | 是否为媒体回放/重复呈现 |
| `event_time_start/event_time_end` | datetime/integer/null | 当前 occurrence revision 使用的 canonical event time 映射快照 |
| `event_time_precision/order_constraints/time_source` | json/enum | 回放与偏序推理所需的版本化时间映射；权威仍在 CanonicalEvent |
| `merge_profile_id/version` | string | 使用的动作合并配置 |
| `clustering_version` | string | 聚类算法与参数版本 |
| `timeline_version` | string | 原视频时间线版本 |
| `source_checksum` | string | 原视频内容版本 |
| `stale_status` | enum | `fresh/stale/invalid` |
| `idempotency_key` | string | 聚合重试去重键 |
| `provenance` | json | 完整来源和策略 |

`CanonicalEvent` 表示规范化的真实或叙事事件：

```text
CanonicalEvent
  canonical_event_id
  normalized_event_type
  event_time_start/event_time_end
  event_time_precision: exact | interval | partial_order | unknown
  time_source
  review_status
  provenance
```

同一 `CanonicalEvent` 可以对应多个媒体 `EventOccurrence`。回放不应被错误去重为一个媒体时间段：

- 用户问“视频中在哪些时间出现”时，返回所有 occurrence，并标记 replay。
- 用户问“事件实际什么时候发生”时，使用 canonical `event_time`；未知时明确回答未知。
- 不得根据回放在媒体中的先后顺序推断真实事件时间。

### 7.13 用户答案协议

回答“XXX 动作发生在什么时候”时执行：

1. 查询当前冻结 revision 中 `verification_status=confirmed` 且 `stale_status=fresh` 的 occurrence。
2. 按原视频 `start_ms` 排序；同一 occurrence 只返回一次。
3. 一个连续动作跨越多个 shard：只返回合并后的一个全局区间。
4. 同一种动作真实发生多次：返回多个独立 occurrence 区间。
5. 不同主体执行相同动作：按主体和 occurrence 分开返回。
6. 重叠 AnalysisWindow 重复检测：去重后只返回一次。
7. 只有粗边界：使用“约在”，并披露 `boundary_precision=coarse`。
8. 回放：媒体时间查询返回多个 occurrence；真实事件时间查询读取 CanonicalEvent。
9. 默认不返回 shard 范围、shard 列表或 local time；这些只存在于 trace/provenance。
10. `DisplayClip` 可在真实范围前后各补约 2 秒，但 `DisplaySpan` 不得改写 `ResultSpan/EventOccurrence`。

标准响应片段：

```json
{
  "answer_status": "answered | answered_with_limitations | insufficient_evidence | unresolved",
  "occurrences": [
    {
      "occurrence_id": "occ_...",
      "subject_refs": ["vehicle_7"],
      "start_ms": 207000,
      "end_ms": 214000,
      "boundary_precision": "refined",
      "is_replay": false,
      "display_clip_ref": "clip_..."
    }
  ],
  "timeline": "original_video_pts",
  "uncertainties": []
}
```

### 7.14 状态、失败与否定语义

| 状态 | 含义 | 能否解释为“未发生” |
|---|---|---|
| `candidate` | 尚未完成事实验证 | 否 |
| `confirmed` | required verifier、关键字段和冲突门禁均通过 | 是事实存在，不代表因果成立 |
| `excluded` | 验证流程正常完成且明确否定目标事实/实体 | 仅对该候选可作否定，不代表未扫描范围 |
| `unresolved` | 语义歧义、主体无法关联、冲突或证据不足 | 否 |
| `stale` | source、timeline、策略或 revision 已过期 | 否 |
| `invalid` | PTS、checksum、Schema、权限或完整性不合法 | 否 |

至少覆盖以下失败：

| 失败 | 处理 |
|---|---|
| PTS 映射失败/非单调 | observation=`invalid`，重建时间映射；不得进入聚类 |
| PhysicalSegment 缺失 | 命中缓存时重建；无法重建则技术失败，不推导动作不存在 |
| source checksum 不一致 | 拒绝读取并标记 stale/invalid |
| timeline revision 过期 | 当前查询拒绝混用；新查询使用新 snapshot |
| 模型动作类型冲突 | 保留冲突，候选进入验证；未解决则 unresolved |
| 主体无法跨分片关联 | profile 要求主体连续时 unresolved，不强行合并 |
| 边界修正失败 | 保留 confirmed 事实和 coarse 范围，阻断精确关系 |
| 聚类预算不足 | 保留未处理 observations/candidates，返回 partial/unresolved，不宣称完整 |
| provider unavailable | 技术失败或能力缺口；不能生成 excluded |
| 查询覆盖不完整 | 只能描述已确认范围；禁止回答“未发生/全部” |

### 7.15 建议数据库关系与索引

以下为目标数据契约和伪 DDL，不是本轮数据库迁移代码：

其中 `original_videos` 只是稳定业务 ID 和 active pointer；不可变媒体、checksum、storage key
与 PTS 权威实际保存在 `original_video_revisions`。运行时文中的 `OriginalVideo` 指当前冻结的
不可变 revision，active pointer 只能在 required stages 全部成功后通过 CAS 切换。

```sql
original_videos(
  video_id PK, active_original_revision_id, active_processing_revision_id,
  created_at, updated_at
)

original_video_revisions(
  original_video_revision_id PK, video_id FK, source_checksum, media_fingerprint,
  storage_key, duration_ms, source_timebase, timeline_version,
  immutable_status, created_at,
  UNIQUE(video_id, source_checksum)
)

frame_sampling_profiles(
  sampling_profile_id PK, frame_sampling_method,
  base_fps, sample_mode, max_frames, min_interval_ms,
  change_threshold, scene_threshold, change_supplement_limit,
  curvestream_lambda, gamma, k_transition, k_key, queue_size,
  algorithm_version, profile_hash UNIQUE, release_state, created_at
)

scan_manifests(
  scan_manifest_id PK, original_video_revision_id FK, source_checksum, timeline_version,
  scan_resolution, scan_step_ms, motion_peak_method,
  motion_peak_algorithm_version,
  motion_peak_percentile, motion_peak_z_threshold,
  motion_peak_min_distance_seconds, motion_peak_merge_window_seconds,
  motion_peak_normalization_version, motion_score_median, motion_score_mad,
  motion_score_p95, motion_score_sample_count, motion_peak_count,
  motion_peak_groups, motion_peak_payload_ref, coverage_ranges, gap_ranges,
  scan_version, config_hash, status, fallback_reason, provenance,
  UNIQUE(original_video_revision_id, scan_version, config_hash)
)

segment_plans(
  segment_plan_id PK, video_id FK, original_video_revision_id FK,
  plan_version, policy_snapshot_id, sampling_profile_id FK,
  scan_manifest_id, source_checksum, timeline_version, status, provenance,
  UNIQUE(original_video_revision_id, plan_version)
)

processing_shards(
  processing_shard_id PK, segment_plan_id FK, video_id FK,
  start_ms, end_ms, ordinal, status, checkpoint_ref,
  sampling_profile_hash, source_checksum, timeline_version, provenance,
  UNIQUE(segment_plan_id, ordinal)
)

analysis_windows(
  analysis_window_id PK, processing_shard_id FK, video_id FK,
  start_ms, end_ms, context_before_ms, context_after_ms,
  source_checksum, timeline_version, window_policy_version,
  mapping_status, provenance
)

physical_segments(
  physical_segment_id PK, analysis_window_id FK NULL,
  processing_shard_id FK NULL, video_id FK, storage_key,
  requested_start_ms, requested_end_ms,
  actual_first_pts_ms, actual_last_pts_ms, timeline_origin_ms,
  source_timebase, timestamp_mapping_version, content_hash,
  ref_count, expires_at, cache_status, provenance
)

original_pts_mappings(
  pts_mapping_id PK, original_video_revision_id FK,
  physical_segment_id FK NULL, analysis_window_id FK,
  local_pts, local_timebase, original_pts, source_timebase,
  local_ms, global_ms, requested_start_ms, actual_first_decode_pts_ms,
  mapping_error_ms, timestamp_mapping_version, mapping_status, provenance,
  UNIQUE(analysis_window_id, local_pts, timestamp_mapping_version)
)

action_observations(
  observation_id PK, video_id FK, processing_shard_id FK, analysis_window_id FK,
  physical_segment_id FK NULL, action_type, normalized_action_type,
  subject_refs, object_refs, action_phase,
  local_start_ms, local_end_ms, global_start_ms, global_end_ms,
  requested_start_ms, requested_end_ms,
  actual_first_pts_ms, actual_last_pts_ms, timeline_origin_ms, source_timebase,
  boundary_precision, confidence, source_model, model_version,
  evidence_refs, root_evidence_family_ids,
  timeline_version, timestamp_mapping_version, source_checksum,
  status, visibility_scope, run_id NULL,
  provenance, idempotency_key UNIQUE
)

occurrence_cluster_decisions(
  cluster_decision_id PK, video_id FK, candidate_cluster_id,
  medoid_observation_id FK, member_observation_ids,
  pairwise_decisions, merge_profile_id, merge_profile_version,
  clustering_version, decision_status, reason_codes,
  timeline_version, source_checksum, provenance, idempotency_key UNIQUE
)

canonical_events(
  canonical_event_id PK, normalized_event_type,
  event_time_start, event_time_end, event_time_precision,
  time_source, review_status, provenance
)

event_occurrences(
  occurrence_revision_id PK, occurrence_id, occurrence_revision,
  canonical_event_id FK NULL, video_id FK,
  action_type, subject_refs, object_refs, start_ms, end_ms,
  event_time_start, event_time_end, event_time_precision, order_constraints, time_source,
  boundary_source, boundary_precision, verification_status, confidence,
  is_replay, verification_aggregate_id, boundary_refinement_result_id NULL,
  merge_profile_id, merge_profile_version, clustering_version,
  cluster_decision_id FK, timeline_version, source_checksum, stale_status,
  idempotency_key UNIQUE, provenance,
  UNIQUE(occurrence_id, occurrence_revision)
)

occurrence_members(
  occurrence_revision_id FK, observation_id FK, member_role,
  membership_score, membership_reason, clustering_version,
  PRIMARY KEY(occurrence_revision_id, observation_id)
)

evidence_spans(
  evidence_span_id PK, video_id FK, occurrence_revision_id FK NULL,
  modality, start_ms, end_ms, source_collection, source_id,
  root_evidence_family_ids, timeline_version, source_checksum,
  stale_status, provenance
)

action_merge_profiles(
  profile_id, version, action_category,
  max_gap_ms, minimum_tiou, minimum_containment,
  maximum_merged_duration_ms, subject_continuity_required,
  object_continuity_policy, trajectory_continuity_threshold,
  minimum_medoid_consistency, ambiguity_margin,
  hard_cut_policy, state_transition_policy, replay_policy,
  required_verifier, boundary_refinement_profile,
  clustering_algorithm, profile_checksum,
  release_state, created_at,
  PRIMARY KEY(profile_id, version)
)

adaptive_candidate_policies(
  policy_id, version, similarity_contract_id, score_calibration_id,
  retrieval_probe_initial, retrieval_probe_max, probe_growth_factor,
  relative_score_ratio, absolute_score_floor,
  branch_candidate_cap, verification_candidate_cap,
  stable_tie_break_rule, release_state, config_hash, created_at,
  CHECK(relative_score_ratio > 0 AND relative_score_ratio <= 1),
  CHECK(retrieval_probe_initial > 0 AND retrieval_probe_initial <= retrieval_probe_max),
  PRIMARY KEY(policy_id, version, similarity_contract_id)
)

display_clips(
  display_clip_id PK, occurrence_revision_id FK, storage_key,
  result_start_ms, result_end_ms, display_start_ms, display_end_ms,
  content_hash, ref_count, expires_at, provenance
)
```

强制索引：

```text
processing_shards(video_id, timeline_version, start_ms, end_ms)
analysis_windows(video_id, timeline_version, start_ms, end_ms)
action_observations(video_id, timeline_version, global_start_ms, global_end_ms)
event_occurrences(video_id, timeline_version, start_ms, end_ms)
evidence_spans(video_id, timeline_version, start_ms, end_ms)
event_occurrences(video_id, action_type, verification_status, stale_status, start_ms)
original_pts_mappings(original_video_revision_id, timestamp_mapping_version, global_ms)
occurrence_cluster_decisions(video_id, timeline_version, decision_status)
occurrence_members(observation_id, occurrence_revision_id)
```

数据库不原地覆盖 revision。重处理时写入新 plan/observation/occurrence revision，旧记录更新 `stale_status=stale` 并保留引用；不能静默删除历史答案依赖的数据。

### 7.16 推荐存储目录与派生缓存规则

```text
storage/
  original/{video_id}/{source_checksum}/source.ext
  manifests/{video_id}/{source_checksum}/
    scan/{scan_version}/manifest.json
    segment-plans/{plan_version}/plan.json
  derived/{video_id}/{source_checksum}/
    physical-segments/{plan_version}/{physical_segment_id}/{timestamp_mapping_version}.mp4
    frames/{strategy_version}/{analysis_window_id}/
    audio/{processing_shard_id}/
    evidence/{revision_id}/
    display-clips/{occurrence_id}/{display_revision}.mp4
  indexes/{video_id}/{revision_id}/{namespace}/
```

推荐默认缓存策略：

- `OriginalVideo`：按业务保留策略管理，不进入普通派生缓存 TTL。
- `PhysicalSegment`：引用归零后保留 72 小时；provider 重试、运行中任务和审计冻结引用会延长生命周期。
- `DisplayClip`：引用归零后保留 7 天；再次播放可重新物化，但 occurrence 时间不得改变。
- 帧、音频和索引：按 active/stale revision 保留策略清理；任何 active answer、人工审核或回放 trace 引用都阻止清理。
- 清理任务先做引用与 lease CAS，再删除对象；删除失败标记 `cleanup_failed` 并重试，不能先删数据库血缘。

上述默认值必须进入版本化 storage policy；部署可调整，但不得在 Agent prompt 中修改。

### 7.17 Trace 与可重放链路

`QueryTrace` 和预处理 trace 必须支持正向与反向追踪：

```text
EventOccurrence
→ occurrence_members
→ ActionObservation
→ AnalysisWindow
→ ProcessingShard
→ SegmentPlan
→ OriginalVideo
```

同时保留：

```text
EventOccurrence
→ supporting/contradicting EvidenceSpan
→ root evidence family
→ source frame/clip/audio/OCR/ASR/model artifact
```

Trace 至少记录全局/局部范围、PTS 映射版本、聚类 pairwise 决策、medoid、profile、验证聚合、边界结果、revision、stale 拒绝和最终答案渲染规则。模型私有思维链不保存；只保存结构化 Decision 类别、Action、Observation 引用和 reason code。

### 7.18 六个强制流程示例

#### 示例一：一个动作跨两个 shard

```text
ProcessingShard A: [03:00, 03:30)
ActionObservation A: [03:27, 03:30), subject=vehicle_7, action=emergency_stop

ProcessingShard B: [03:30, 04:00)
ActionObservation B: [03:30, 03:34), subject=vehicle_7, action=emergency_stop

AnalysisWindow 在 03:30 两侧重叠；轨迹、动作生命周期和主体连续。
verify_candidate: confirmed
refine_span_boundary: [03:27, 03:34), refined
EventOccurrence: [03:27, 03:34)
```

用户答案：“车辆在原视频 **03:27–03:34** 发生了一次急停。”不得返回两个 shard 或两个动作。

#### 示例二：同一动作真正发生两次

```text
Occurrence 1: [03:27, 03:34), subject=vehicle_7
Occurrence 2: [08:41, 08:48), subject=vehicle_7
```

两段之间存在完整动作终止和新的 onset，时间远超 profile gap。用户答案返回两个区间，不得因动作标签相同而合并。

#### 示例三：重叠 AnalysisWindow 重复检测

```text
Window A observation: [05:10.0, 05:14.2)
Window B observation: [05:10.1, 05:14.0)
root evidence、主体、轨迹和动作相同
```

去重/聚类后只生成一个 occurrence；两条原始 observation 仍保留为 members。

#### 示例四：不同主体执行相同动作

```text
person_1 running: [06:00, 06:08)
person_2 running: [06:02, 06:09)
```

即使时间重合、动作相同，也因主体不同生成两个 occurrence，答案按主体分开。

#### 示例五：视频回放

```text
Occurrence A: [10:02, 10:09), is_replay=false
Occurrence B: [18:20, 18:27), is_replay=true
canonical_event_id=accident_42
```

“视频中何时出现”返回 A、B；“事故实际何时发生”读取 `CanonicalEvent.event_time`，未知时回答未知。

#### 示例六：事实已确认但边界仍粗

```text
verification_status=confirmed
start/end=[12:30, 12:38)
boundary_precision=coarse
boundary refinement=unresolved
```

用户答案：“该动作**约在 12:30–12:38** 发生；动作已确认，但起止边界仍是粗粒度。”禁止输出伪造的毫秒精度或依赖该精度的因果边。

## 8. 分阶段实施计划（本阶段只规划）

### 8.0 拟落地文件映射（不在本阶段修改）

| 责任 | 目标文件/目录 | 说明 |
|---|---|---|
| 因果契约 | `E:\code\my_code\XiheVideo\agent\query\causal\contracts.py` | query type、role、Observation、Candidate、evidence packet、错误码 |
| 因果控制器 | `E:\code\my_code\XiheVideo\agent\query\causal\phase_controller.py` | 状态转移、阶段工具视图、结果字段门禁 |
| 定位/验证/边界 | `E:\code\my_code\XiheVideo\agent\query\causal\localization.py`、`candidate_verifier.py`、`boundary_refiner.py` | 动态候选策略、唯一 fallback、语义验证和时间修正分权 |
| 主 ReAct | `E:\code\my_code\XiheVideo\agent\query\QueryEngine.py` | phase gate、trusted context、final gate、trace |
| 意图路由 | `E:\code\my_code\XiheVideo\agent\query\intent_router.py`、`modelClient.py` | cause/result/purpose/identity/counterfactual 分类和 embedding policy |
| 高层工具 | `E:\code\my_code\XiheVideo\agent\tools\<CausalFacade>` | locate、expand、verify、causal evidence、sufficiency |
| 工具注册 | `E:\code\my_code\XiheVideo\agent\tool_registry.py`、`agent\services\tool_registry_service.py` | canonical tool、role、allowlist、能力门禁 |
| 检索 port | `E:\code\my_code\XiheVideo\agent\services\embedding_retrieval_service.py`、`agent\retrieval\` | XiHeRAG VectorStore 算法的 XiheVideo 适配；纯候选召回，不暴露物理索引或答案循环 |
| 媒体时间 | `E:\code\my_code\XiheVideo\agent\media\timeline.py`、`pts_mapping.py`、`ffprobe_timestamps.py` | OriginalVideoRevision、真实 decoder PTS、stream-copy/VFR 映射和误差 |
| 预处理 | `E:\code\my_code\XiheVideo\agent\preprocessing\` | ScanManifest、轻扫、智能切分、SegmentPlan、ProcessingShard、AnalysisWindow、PhysicalSegment |
| 抽帧 | `E:\code\my_code\XiheVideo\agent\frames\` | `fps_change_strategy.py`、`curvestream_strategy.py`、profile registry、FrameSelection；不以项目名命名生产策略 |
| 动作观察与 occurrence | `E:\code\my_code\XiheVideo\agent\events\observation.py`、`occurrence_aggregator.py`、`merge_profile.py`、`canonical_event.py` | append-only ActionObservation、complete-link/medoid、EventOccurrence/CanonicalEvent |
| 答案渲染 | `E:\code\my_code\XiheVideo\agent\query\causal\answer_renderer.py` | 只从 confirmed fresh occurrence 和 SufficiencyDecision 生成全局时间答案 |
| 批处理 | `E:\code\my_code\XiheVideo\agent\batch\` | scheduler、resource pool、fairness、retry、cancellation |
| Runtime | `E:\code\my_code\XiheVideo\agent\runtime\` | AgentDefinition、loop、budget、supervisor、replay、transcript |
| Repository/migration | `E:\code\my_code\XiheVideo\agent\services\repository.py`、`migrations.py`、`revision_service.py`、`artifact_gc.py` | canonical 表、Occurrence repository、唯一键、CAS、revision/缓存清理、append-only ledger |
| 契约测试 | `E:\code\my_code\XiheVideo\tests\causal\`、`tests\events\`、`tests\media\`、`tests\retrieval\`、`tests\indexing\`、`tests\runtime\` | 先红后绿；真实 registry、PTS、跨 shard occurrence 和 18 项矩阵均覆盖 |

这些路径是实施时的目标边界，不表示文件当前已经存在或本轮已经修改。

### Phase 0：契约与基线冻结

**目标：** 在写代码前冻结角色、状态、错误码和版本字段。

**产出：**

- `causal_roles`、canonical tool 名称和 alias 表；
- `CausalPhase` 转移矩阵；
- `LocalizationObservation`、`VerificationAggregate`、`CausalEvidencePacket`、`SufficiencyDecision` schema；
- `OriginalVideoRevision`、`SegmentPlan`、`ProcessingShard`、`AnalysisWindow`、
  `PhysicalSegment`、`OriginalPtsMapping`、`FrameSamplingProfile` schema；
- `ActionObservation`、`ActionMergeProfile`、`OccurrenceClusterDecision`、
  `EventOccurrence`、`CanonicalEvent`、`occurrence_members` schema；
- `AnalysisWindowMapping`、`EmbeddingDecision`、`AdaptiveCandidatePolicy`、`BoundaryRefinementResult`、
  `QuerySnapshot`、`AnswerEnvelope` schema；
- `EmbeddingRecord`、`vector_index_entries`、`index_manifests`、`base_index_revisions` schema，
  以及 PostgreSQL 逻辑记录到 Milvus collection/partition/primary key 的映射契约；
- 错误码：`causal_capability_unavailable`、`localization_unavailable`、`embedding_before_localization`、`candidate_unverified`、`causal_evidence_incomplete`、`sufficiency_failed`；
- QueryTrace 字段和事件 envelope；
- PostgreSQL 表、唯一键、索引、visibility、事务/CAS 和 replay digest；Milvus schema、过滤字段、ANN 参数、generation readiness 与失败关闭规则；
- 原始 Query 与 Retrieval Seed 的独立编码/召回/排名字段、兼容性门禁、分支内分数校准、
  相对最佳分动态阈值、绝对质量下限、probe 扩展/截断、时间聚类、根证据折叠和 capped
  `seed_rank_vote` 契约；
- 旧非因果流程兼容边界。

**退出条件：** 评审通过且任何字段含义不存在双重解释。

### Phase 1：真实 causal 工具池与能力过滤

**目标：** 让生产 `assemble_tool_pool()` 真正拥有三类硬能力，而非只在测试中手工注入。

**范围：**

- 注册 `locate_video_candidates`、`search_video_embeddings`、`expand_similar_occurrences`、
  `verify_video_candidate`、`refine_span_boundary`、`retrieve_causal_evidence`、
  `check_causal_sufficiency`；
- 建立 `causal_roles` 解析器；
- 修订 intent capability filtering；
- 保留旧工具 adapter 和非因果路径。

**验收：** 真实工具池在 causal intent 下能报告缺失 role；generic `get_evidence`/`search_events` 不能单独冒充验证或因果证据。

### Phase 2：ReAct Controller 与最终门禁

**目标：** 使用户给出的五步轨迹成为代码可验证的执行协议。

**范围：**

- `anchor_rank → embedding_decision → [expand_similar_occurrences] → anchor_confirm` 是唯一合法扩展路径；验证开始后扩展分支永久关闭；
- 用显式 `embedding_decision` 替换当前相互矛盾的 optional action 状态；
- embedding-before-localization 零执行；
- skip embedding 分支关闭；
- 动态合格候选顺序验证、`K_probe/K_cap` 资源边界与共享一次 `query_only_fallback_used`；
- question_kind 搜索顺序和逐方向 coverage；
- verifier/refiner 字段白名单与事务回退；
- 结果字段校验和 phase rejection；
- Controller 内部调用 `check_causal_sufficiency`；
- 最终回答统一经过 `before_final_answer`。
- `answer_renderer` 只能读取 `verification_status=confirmed`、`stale_status=fresh` 的
  `EventOccurrence`，并严格区分 ResultSpan、DisplaySpan、媒体 occurrence time 和
  CanonicalEvent event_time。

**验收：** 同时通过 expand、skip、early-reject、missing-field、第一候选错但第二候选正确、
fallback 共享一次、question_kind 顺序、boundary 越权拒绝、unresolved、缓存 anchor 仍强制
verify 等轨迹测试。

### Phase 3：预处理与动态抽帧

**目标：** 完成强制预处理、智能切分和可配置抽帧。

**范围：**

- `ScanManifest` 和轻量扫描；
- `optical_flow_mean` / `normalized_gray_diff` 两种轻扫运动分数实现，以及基于视频内
  P95 或 `robust_z_score >= 3.0` 的自适应峰值检测；
- 峰值局部极大值、1 秒合并窗口、2 秒最小距离、降级原因和确定性 manifest 持久化；
- `SmartSegmentPlanner`；
- `OriginalVideoRevision` 与 `OriginalPtsMapping`；
- 连续无缺口的 `ProcessingShard` 和可重叠 `AnalysisWindow`；
- `FrameSamplingProfile`、profile hash 与 `FrameStrategyRegistry`；
- `fps_change` 策略：基础 FPS、变化触发补帧、限帧和 provenance；
- `curvestream` 策略：迁入曲率算法并修复 queue/max/状态/分数元数据；
- 删除现有“强制把所有抽帧请求改为 CurveStream”的 provider 行为；
- `AnalysisWindowMapping`、CFR/VFR PTS 和跨 shard fragment 合并；
- append-only `ActionObservationRepository`、同源重复折叠、complete-link/medoid occurrence
  聚类、`ActionMergeProfile` 和 pairwise 决策 trace；
- `EventOccurrenceRepository`、`occurrence_members`、CanonicalEvent linking、stale revision；
- revision/readiness gate。

**验收：** 扫描只执行一次；运动峰值只使用扫描帧和当前视频自身的 P95/robust-z 分布，
两种方法、算法版本、median/MAD/P95、coverage/gap、峰值组及降级原因可追踪；候选峰值
按 1 秒窗口合并、组间按 2 秒最小距离执行确定性非极大值抑制；修改正式抽帧
`change_threshold` 不得改变同一 snapshot 的轻扫峰值结果；策略快照隔离、
`fps_change|curvestream` 两种模式可切换、
`xiherag/auto/hybrid` 不能作为生产枚举、请求策略不会被静默改写、参数变化生成新版本并
使旧 checkpoint 失效、帧质量元数据可检索、超过两小时 CFR/VFR 的绝对 PTS
单调且跨 shard occurrence 不被裁剪；一个连续动作跨任意数量 shard 只生成一个 occurrence，
同类独立动作和不同主体动作保持多个 occurrence。

### Phase 4：多视频并发与企业级 Runtime

**目标：** 采用 XiheVideo Agent 形式并达到企业级运行要求。

**范围：**

- AgentDefinition、ToolSpec、权限三态、预算、deadline；
- durable transcript、replay、parent-child cancellation；
- append-only ledger、orphan tool call、Observation artifact/投影和 reexecute 新 run；
- VideoBatchScheduler、GPU/CPU/IO resource pool、tenant fairness；
- checkpoint/resume、幂等重试、artifact 隔离。

**验收：** 单视频失败隔离、取消资源释放、恢复不重复计费/计调用、replay 不调用
provider 且结果一致、orphan 不被视为成功、子 Agent 无权发布答案或修改 revision。

### Phase 5：联调、灰度和回滚

**目标：** 逐步替换旧链路，不一次性切换全部生产请求。

**顺序：**

1. 离线双写：旧索引与新 revision 并行生成；
2. 影子构建 ActionObservation/EventOccurrence，并与人工标注比较聚类、边界和 PTS；
3. 影子因果 ReAct 与 answer renderer：只记录轨迹和拟答，不影响线上答案；
4. 小比例租户启用新 causal facade；
5. 比较 localization-first、embedding 使用率、验证通过率、跨 shard occurrence、重复折叠、
   unresolved、PTS 误差和延迟；
6. 达到门槛后逐步扩大；
7. 任一门禁指标回退到旧非因果路径或结构化 unresolved，不回退到无门禁回答，也不把
   新 revision 静默切回旧时间轴。

## 9. 测试与验收矩阵

### 9.1 EventOccurrence 与全局时间轴 18 项强制验收矩阵

本矩阵是发布门禁，不是示意性用例。每一行都必须落成独立自动化验收，测试夹具必须保存
原始 observation、聚类决策、occurrence revision 和最终答案渲染结果；任何一列缺失都
视为该项未覆盖。

| ID / 场景 | 输入条件 | 原始 `ActionObservation` | 预期聚类结果 | 预期 `EventOccurrence` | 预期用户回答 | 禁止行为 |
|---|---|---|---|---|---|---|
| 1. 动作跨两个 shard | Shard A `[03:00,03:30)`、B `[03:30,04:00)`；窗口各扩 3 秒；同车、急停、无硬切 | A=`[03:27,03:30)` ongoing；B=`[03:30,03:34)` offset；两者均映射到同一 timeline | 同源去重后由 complete-link 形成 1 簇；主体、轨迹、生命周期均连续 | 1 个 confirmed occurrence=`[03:27,03:34)`，members=[A,B] | “车辆在原视频 03:27–03:34 发生了一次急停。” | 返回两个事件、返回 shard A/B 列表，或把 `[03:00,04:00)` 当动作时间 |
| 2. 动作跨三个以上 shard | 连续驾驶跨 4 个无重叠 shard；AnalysisWindow 有上下文；profile 最大 occurrence 时长覆盖该动作 | 4 条同主体 `onset/ongoing/ongoing/offset`，全局区间首尾连续 | 所有 pairwise hard gate 和 medoid 一致性通过，形成 1 簇；不能依靠邻接桥接偷过 complete-link | 1 个 confirmed occurrence，范围由首个 onset 到最终 offset，引用全部 4 条成员 | 只返回一个全局时间区间，并可说明动作跨多个处理单元 | 每个 shard 生成一个 occurrence，或因跨 3 个以上 shard 强制截断 |
| 3. 同一动作不连续发生多次 | 同一车辆在 03:27 和 08:41 分别急停；中间存在 terminal、长 gap 和新 onset | O1=`[03:27,03:34)`；O2=`[08:41,08:48)`；action 相同、subject 相同 | hard gate 因 terminal/gap 拆为 2 簇 | 2 个 confirmed occurrence，分别保持各自 evidence/members | “共发生两次：03:27–03:34、08:41–08:48。” | 因动作标签和主体相同而合并成超长区间 |
| 4. 相同动作但主体不同 | person_1、person_2 在重叠时间奔跑 | O1 person_1=`[06:00,06:08)`；O2 person_2=`[06:02,06:09)` | 主体不可合并门禁生效，形成 2 簇 | 2 个 occurrence，各自绑定 subject_refs | 按主体分别给出两个区间 | 仅按 tIoU 合并，或丢失主体信息 |
| 5. 重叠窗口重复检测 | 相邻 AnalysisWindow 都覆盖 05:10–05:14，root evidence、输入指纹、主体与轨迹相同 | O1=`[05:10.0,05:14.2)`；O2=`[05:10.1,05:14.0)` | 先归入同源重复组，再形成 1 个 occurrence 簇；原始 O1/O2 均保留 | 1 个 confirmed occurrence，`occurrence_members` 有两条记录 | 只回答一次 | 删除原 observation、返回两次，或把去重结果当作没有 lineage 的新事实 |
| 6. 短动作落在分片边界 | 碰撞 onset 在 shard A 尾部、offset 在 B 首部；粗 locator 精度不足 | A/B 两条 coarse observation，共享对象轨迹与碰撞声 | 形成 1 个 provisional 簇；verify confirmed；refiner 使用帧/声边界修正 | 1 个 refined occurrence，范围跨越真实边界且不受 03:30 切点限制 | 返回修正后的一个全局区间 | 只取任一 shard 内半段、把切点当动作开始/结束，或未验证就回答 |
| 7. 长动作超过最大 shard 时长 | 驾驶持续 90 分钟，shard 最大 10 分钟；持续动作 profile 最大合并时长为 120 分钟 | 多条同主体 ongoing observation，只有第一条 onset、最后一条 offset，中间 coverage 完整 | 通过生命周期、轨迹和 complete-link 约束形成 1 簇 | 1 个 90 分钟 occurrence，members 可来自全部 shard | 返回一个 90 分钟全局区间并标明是持续状态 | 因单 shard 上限拆成 9 个用户事件，或无视 profile 最大 occurrence 时长 |
| 8. 硬切前后标签相同 | 硬切前后均检测到“奔跑”，无可靠实体/轨迹连续证据 | O1 硬切前；O2 硬切后；subject association 不同或未知 | `hard_cut_policy=require_continuity` 失败，拆为 2 簇；若主体仍不明则各自 unresolved | 独立验证后为 2 个 occurrence；不能确认时不生成伪 confirmed | 回答两个独立时间，或披露无法确认是否同一主体 | 跨硬切自动合并，或以标签相同替代实体连续证据 |
| 9. 回放或闪回 | 同一事故在 10:02 和 18:20 出现，第二段识别为 replay | 两组 observation 的媒体时间不同，语义/实体证据指向同一叙事事件 | 媒体时间形成 2 个 occurrence 簇；canonical linking 单独执行 | 2 个 EventOccurrence 共享 1 个 CanonicalEvent；第二个 `is_replay=true` | 问“视频中何时出现”返回两段；问“实际何时发生”读取 event_time，未知则答未知 | 把两个媒体 occurrence 去重成一个，或用播放顺序伪造真实事件时间 |
| 10. stream-copy 关键帧偏移 | requested start=180000ms，实际首帧 PTS=179520ms；模型 local=`[4000,7000)` | observation 保存 requested、actual、timeline_origin、local 与 mapping version | 使用实际 PTS 映射后参与正常聚类；映射误差进入 metric | occurrence=`[183520,186520)`，而不是 `[184000,187000)` | 按原视频约 03:03.520–03:06.520 返回，精度取决于映射质量 | 使用 `requested_start + local`、帧号/平均 FPS，或隐藏 480ms 偏移 |
| 11. 边界修正失败 | 动作事实可确认，但关键起止帧缺失或 refiner unavailable | coarse observation=`[12:30,12:38)`；VerificationAggregate=confirmed；BoundaryRefinementResult=unresolved | 事实簇保持，不因 refiner 失败删除 | 1 个 confirmed occurrence，`boundary_precision=coarse` | “约在 12:30–12:38；动作已确认，但边界为粗粒度。” | 撤销事实、伪造毫秒时间，或建立依赖精确边界的关键因果边 |
| 12. 主体跨分片关联失败 | profile 要求主体连续，但 A/B 的 track/entity 无法可靠关联 | 时间相邻、动作同类，subject_refs 一侧未知或相互冲突 | 不自动合并；保留两个 provisional/unresolved 簇和 association gap | 不产生一个 confirmed 跨 shard occurrence；可保留 unresolved revision | 披露“无法确认两段是否属于同一主体”，只列已独立确认部分 | 为减少结果数强行合并，或把关联失败解释为动作未发生 |
| 13. checksum/timeline 不一致 | 两条 observation 使用同 video_id，但 source checksum 或 timeline_version 不同 | O1=fresh；O2=旧 revision/stale | 聚类入口拒绝 O2，记录 `cross_timeline_mapping_rejected` | 当前 revision 只允许由 fresh 成员生成；旧 occurrence 标 stale | 返回当前可验证结果并披露旧数据不可混用；无 fresh 结果则 unresolved | 混合不同媒体版本、覆盖旧 revision，或静默复用旧时间 |
| 14. 模型结果冲突 | 同一时间/主体，一个模型报急停，另一个报正常停车，语义未能兼容 | 两条重叠 observation，action_type 冲突，各有支持证据 | 保留冲突候选，禁止在聚类阶段选高分者冒充事实；进入 verifier | verifier 能消解时生成对应 confirmed occurrence；不能消解则 unresolved 且保留反证 | “现有证据无法确定是急停还是正常停车”，或仅回答已确认类型 | 直接按 confidence/embedding score 决定动作类型，或删除反证 |
| 15. 技术失败不能推导不存在 | provider unavailable、某时间段 not_indexed 或聚类预算耗尽 | 可能没有 observation，或只有部分 coverage observation | 只聚类已处理成员，并保留 gap/partial 状态 | 已确认 occurrence 可返回；未覆盖区间不产生 `excluded/event_absent` | “当前因技术/覆盖限制无法判断完整视频中是否发生。” | 回答“没有发生”、将空技术结果写成 excluded，或宣称 exhaustive |
| 16. 用户答案不得泄漏局部时间 | PhysicalSegment local=`[4s,7s)`，全局映射=`[03:03.520,03:06.520)`，shard=`[03:00,03:30)` | observation 同时保存 local/global 与 lineage | 只按 global 范围聚类 | occurrence 只暴露全局 `start_ms/end_ms`；local 仅 provenance | 返回 03:03.520–03:06.520；DisplayClip 可另带上下文 | 返回“分片 7 的 4–7 秒”、shard ID 列表或 `[03:00,03:30)` |
| 17. 一个连续动作最终只返回一个区间 | 多 locator、多窗口、多 shard 共 8 条 observation，均指向同一连续跌倒生命周期 | 同源去重后仍有多个模型成员；主体、轨迹、onset→terminal 一致 | complete-link/medoid 最终 1 簇；聚类前后计数可观测 | 1 个 confirmed/refined occurrence，8 条成员完整可追踪 | 只返回一个原视频全局区间和一次动作 | 按模型、窗口、证据模态或 shard 重复回答 |
| 18. 多次独立动作最终返回多个 occurrence | 同一主体在三个相隔较远时段排队；每次均有结束状态和新 onset | 三组 observation，各组内部有重叠窗口重复检测 | 组内去重，组间因 gap/terminal/new onset 拆为 3 簇 | 3 个 confirmed occurrence，按 start_ms 稳定排序 | 返回三个独立区间，数量与 occurrence 一致 | 跨长 gap 合并、只返回最高分一次，或把一个 occurrence 重复多次 |

矩阵的共同断言：所有用户可见范围均为 `OriginalVideo` 全局半开区间；所有聚类决策可
追踪到 pairwise hard gate、medoid、merge profile 和版本；技术失败、unresolved、stale、
invalid、partial 均不能被渲染为动作不存在。

### 9.2 因果 ReAct

- 直接自然语言答案不能绕过定位；
- 第一个有效工具动作必须是定位，或有 fresh cached anchor 并记录 `skipped_existing_anchor`；
- embedding-before-localization 的 handler 调用次数为 0；
- 定位后可选择 `use_embedding`；
- 高质量 seed 可选择 `skip_embedding`；
- 多 seed/覆盖不足时，服务端可把 `skip_embedding` 改写为 `embedding_required`；
- `use_embedding` 必须从 QuerySnapshot 读取冻结原始 Query，并与合格 Retrieval Seed 分别编码、分别召回、分别保存 raw score/rank；rewrite 不能替代原始 Query；
- Query、Seed、Candidate 的模型版本、维度、归一化、metric、`similarity_contract_id` 或 generation 不兼容时失败关闭；
- seed 分支失败仍保留 query 分支候选；多个 seed 对同一 occurrence 只取最大受限票，不能累加刷票；
- query/seed 命中必须先做时间聚类和重复帧/根证据折叠，再输出独立 occurrence 候选；
- embedding/provider 不可用时不把“未扩展”解释为“没有相似 occurrence”；
- 验证前不能 retrieve causal evidence；
- 未验证候选不能成为 selected anchor；
- 第一候选被拒绝、第二候选正确时最终选择第二候选；
- 无候选与动态合格候选集全部未确认共享一次 query-only fallback，第二次触发被拒绝；
- verifier 修改边界、refiner 修改语义字段时失败关闭；
- `cause/purpose/result/identity/counterfactual/hidden_intent` 使用各自冻结搜索顺序；
- 缺少 before/target/after 或 packet ref 不能进入 sufficiency；
- 未调用 `check_causal_sufficiency` 不能回答；
- 技术失败不能转成事件不存在；
- `cause/result/purpose/identity/counterfactual/hidden_intent` 全部进入 causal route。
- hidden_intent 的 media_context/media_analyze 调用次数为 0；
- 因果媒体增强最多一次且不创建 child Agent。

### 9.3 真实工具注册和能力过滤

- `assemble_tool_pool()` 的三类 role 检查；
- explicit `allowed_tools` 缺 role 时结构化拒绝；
- deny rule/ACL 不被 causal 能力补全绕过；
- 旧子 Agent 的工具集合不被新 facade 污染；
- provider unavailable 与 capability missing 使用不同错误码。

### 9.4 预处理和抽帧

- ScanManifest 持久化、checksum 校验和复用；
- scan failure fallback 可解释；
- `optical_flow_mean` 与 `normalized_gray_diff` 的方法、算法版本、归一化版本和参数进入
  ScanManifest；至少一个方法具备生产实现，方法切换必须生成新的 snapshot/config hash；
- 峰值候选先满足局部极大值，再使用视频内 P95 或 `robust_z_score >= 3.0` 判定；禁止使用
  正式抽帧 `change_threshold` 作为轻扫阈值；
- 间隔不超过 1 秒的候选只能形成一个峰值组，峰值组代表点之间必须满足 2 秒最小距离；
  组内成员、代表点、抑制原因和 tie-break 结果可重放；
- 静态视频、持续匀速运动、突发运动、压缩噪声和亮度变化视频均有确定性峰值测试；
- 轻扫不完整时保留 `partial`、coverage gap 和降级原因，不能把“没有峰值”转换为“没有事件”；
- 同一 ScanManifest 重放时，motion score 分布、`motion_peak_id`、时间戳和分组结果一致；
- smart segmentation 满足最小/最大时长且不产生缺口；
- `fps_change/curvestream` 动态切换；
- 显式 `fps_change` 请求不再被 provider 强制改写为 `curvestream`；
- `xiherag/auto/hybrid` 被生产 schema 拒绝，旧配置映射必须记录迁移来源；
- CurveStream queue/max/state/score/strategy version；
- 全局配置修改不影响已创建 job；
- 跨 shard 的 before/target/after 不被切分边界截断；
- CFR 与 VFR 的 PTS 单调、半开区间和 local→absolute 映射正确；
- 超过两小时视频可从已完成 shard 恢复且不会提前发布 basic_ready；
- 删除并重建派生索引后 source mapping 与 canonical evidence 等价。

### 9.5 并发、运行时和安全

- 多视频目录/索引/revision 不串写；
- GPU/CPU/IO/租户配额生效；
- 单视频失败不阻塞其他视频；
- cancel/timeout 释放所有资源；
- resume 使用原预算和 snapshot；
- transcript 可重放且没有孤立 tool_use；
- replay 默认调用 provider 次数为 0；显式 reexecute 产生新 run_id；
- orphaned tool call 不生成成功 Observation，只允许幂等新 attempt；
- 模型不能覆盖 trusted scope、ACL、revision、deadline、budget；
- 内容提示注入不能改变工具白名单。

### 9.6 向量索引、Query+Seed、overlay 与确定性融合

- 生产实际浮点向量只存在 Milvus；PostgreSQL 的 `embedding_records/vector_index_entries/index_manifests/base_index_revisions` 不含向量数组，SQLite/LEANN 不参与生产 fallback；
- 每个 ready `EmbeddingRecord` 恰好映射到一个同 generation 的 Milvus 主键；缺失、重复、孤儿或 checksum 不一致都会阻止 manifest 发布；
- `index_manifests` 与 Milvus 对模型、维度、归一化、metric、schema、过滤字段、ANN 参数、行数和 content digest 的一致性逐项验收；
- Milvus collection 存在、segment ready 或 `exists(any)` 不能单独发布 `base_index_revision`；部分写入、未 load index 或 provider unavailable 保持旧 active revision；
- Milvus 不可用时生成 `projection_pending|failed_retryable|unavailable`，禁止把向量降级写入 PostgreSQL、SQLite 或本地 sidecar；
- ANN 在候选生成前按 tenant/organization/video/revision/timeline/channel/model/contract/generation/status 做过滤或等价物理隔离；仅结果后过滤的实现验收失败；
- 删除、重建、后端切换和抽帧数量减少使用新 generation + manifest 校验；旧向量不能混入新 QuerySnapshot，也不能留下无映射孤儿；
- `text/visual/frame_visual` 的 document/query/seed 编码模型、维度和相似度语义逐通道一致，尤其禁止同维不同模型混存以及不同维度静默截断；
- 因果/动作查询无合格 Retrieval Seed 时 `expand_similar_occurrences` handler 调用次数为 0；selected anchor 或任意相似帧不能替代 Retrieval Seed；
- QuerySnapshot 中的原始 Query 必须产生独立 query-to-candidate 排名；rewrite 只产生附加排名且不能覆盖原始 Query 命中；
- 每个合格 seed 产生独立 seed-to-candidate 排名；query/seed 的 raw score、rank 和 votes 写入不同字段，同一物理通道也不能相互覆盖；
- Query、每个 Seed 及每个兼容模态通道分别使用版本化校准器转换为 `[0,1]` 且越大越相似的分数；不能跨分支复用 `best_score`，不能对未校准 cosine/distance 直接乘系数；
- 每个分支的动态阈值为 `max(absolute_score_floor, best_score * relative_score_ratio)`；最高分低于绝对下限时该分支必须返回零合格候选，禁止补足固定 K；
- 当前 probe 的末位分数仍达到动态阈值时必须继续有界扩展，直到低于阈值、结果耗尽或达到 `retrieval_probe_max`；达到硬上限仍未越过阈值时标记 `qualified_range_incomplete`；
- 阈值内命中全部获得 eligibility；`branch_candidate_cap/verification_candidate_cap` 只作资源上限，截断部分记录 `qualified_but_not_scheduled`，不能据此产生 exhaustive 否定；
- seed 优先复用当前 generation 的覆盖 evidence embedding；专用 SeedEncoder 只能在 `similarity_contract_id` 允许的输入模态和角色配对下使用；
- seed 分支超时、错误或契约不兼容不删除 query 候选；多个 seed 对同一 occurrence 取最大贡献并受 `seed_total_weight_cap` 限制；
- 时间聚类和根证据折叠保证密集相似帧只占一个 occurrence 名额，同时保留语义相同但时间分离的多个 occurrence；
- query/seed/keyword/ASR/OCR/视觉通道按独立列表生成，原始分数不跨量纲直接相加；
- Query 主干使用 Family-aware Weighted RRF，Seed 只通过独立 capped `seed_rank_vote` 参与；改变原始 cosine/BM25 数值尺度不改变 rank-only 融合顺序；
- Seed 票只影响候选排序，不进入 evidence family votes、事件置信度、confirmed 状态或因果等级；所有扩展候选仍必须进入 `verify_candidate`；
- semantic-compatible NMS 不把同一时间但不同主体/动作的候选误合并；
- QueryEvidenceOverlay 只对创建它的 run 可见，不改变固定基线排名；
- 后台新 revision 不影响运行中 QuerySnapshot；
- `searched_complete` 只能由无 gap 的原子覆盖聚合，provider failure 不得被聚合为 complete。

### 9.7 Feature flag 与旧路径回归

- `general` 与旧 non-causal QA 在新 feature flag 关闭时行为保持一致；
- `progressive_indexing_enabled`、`hybrid_video_retrieval_enabled`、
  `progressive_causal_qa_enabled`、`causal_media_enrichment_enabled` 分阶段独立启用；
- 关闭任一在线 flag 不删除已发布 revision、canonical evidence、overlay、packet 或 trace；
- 进行中查询继续使用冻结 snapshot，不因 flag 或后台 revision 变化而切换路径。

## 10. 可观测性与错误语义

### 10.1 强制指标

以下指标必须按 `tenant_id/video_id/original_video_revision_id/policy_snapshot_id` 聚合；高基数
成员 ID 只进入 trace，不作为时序指标标签。阈值在灰度基线上冻结，文档先规定口径：

| 指标 | 定义与用途 |
|---|---|
| `processing_shards_per_video` | 每个 SegmentPlan 实际产生的 shard 数；异常突增用于发现 planner 退化或边界抖动 |
| `analysis_windows_per_video` | 每视频 AnalysisWindow 数及 `windows/shards` 比例；监控上下文扩窗和重复分析成本 |
| `motion_scan_coverage_ratio` | 轻扫有效样本覆盖时长 / 视频时长；按 `coverage_ranges` 与 `gap_ranges` 分解，不能把 partial 当 complete |
| `motion_score_p95` | 每个 ScanManifest 的视频内运动分数 P95；用于检查阈值漂移和异常视频分布，不作为跨视频绝对阈值 |
| `motion_peak_count` | 经过局部极大值、合并窗口和最小距离抑制后的峰值组数量；同时记录 raw candidate 数 |
| `motion_peak_merge_ratio` | `(raw_peak_candidates - motion_peak_count) / raw_peak_candidates`；用于发现噪声、步长或合并参数退化 |
| `motion_peak_degraded_total` | `MAD=0`、样本不足、provider fallback 或 coverage gap 导致的降级次数；必须按 reason_code 分解 |
| `action_observations_raw_total` | 聚类前原始 ActionObservation 数，按 action/model/status 统计 |
| `occurrence_clusters_before_after` | 输入 observation/duplicate group 数与输出 provisional/confirmed occurrence 数，禁止只报最终数量 |
| `cross_shard_occurrence_total` | members 涉及两个及以上 shard 的 occurrence 数；同时记录最大 shard 跨度 |
| `duplicate_detection_collapse_ratio` | `(raw_observations - deduplicated_roots) / raw_observations`；按窗口重叠和模型来源分解 |
| `unresolved_occurrence_ratio` | unresolved occurrence 或 provisional cluster / 全部待判定 cluster；按主体关联、冲突、技术失败原因分解 |
| `boundary_refinement_success_ratio` | refined/exact 成功数 / 实际请求 refiner 数；另报 coarse 保留与越权拒绝数 |
| `pts_mapping_error_ms` | 映射点 `global_ms` 与 decoder/original PTS 真值的绝对误差分布，至少输出 p50/p95/p99/max 和非单调计数 |
| `occurrence_clustering_latency_ms` | 去重、pairwise feature、complete-link/medoid、decision persistence 的端到端耗时分布 |
| `physical_segment_cache_hit_ratio` | 可用且 checksum/mapping version 匹配的 PhysicalSegment 命中数 / 请求数；stale 命中不计成功 |
| `stale_revision_rejection_total` | 因 source checksum、timeline、index generation、profile hash 或 occurrence revision 过期而拒绝的读取/合并次数 |
| `adaptive_candidate_qualified_ratio` | 动态阈值内合格命中数 / 实际 probe 命中数；按 Query/Seed、channel、contract 和 policy version 分解 |
| `adaptive_threshold_distribution` | `best_score`、`absolute_score_floor`、`relative_score_ratio` 与最终 threshold 的 p50/p95/p99；只比较同一校准契约 |
| `retrieval_probe_expansion_total` | 首轮 probe 后因末位分数仍在阈值内而扩展的次数、最终 probe 深度与达到硬上限次数 |
| `qualified_candidate_truncation_total` | 因 branch/verification cap 未调度的合格候选数；必须同时记录 `qualified_range_incomplete` 和 coverage 影响 |
| `adaptive_candidate_verification_success_ratio` | 已验证动态合格候选中的 confirmed 比例，并按稳定 rank bucket、通道和 policy version 分解 |

同时必须保留 `localization_first_rate`、`embedding_use/skip/forced/unavailable`、动态候选合格率、
probe 扩展/截断率、动态候选验证通过率、
唯一 fallback 使用率、before/target/after coverage、SufficiencyDecision 分布、队列等待、资源 lease、
取消释放时延和 revision CAS 冲突，才能把预处理质量与在线答案质量关联起来。

### 10.2 Trace 事件与血缘

每次动作写入：

```text
run_id / query_trace_id / step_id / tool_call_id
phase / action / tool_name / role
video_id / revision_id / timeline_version
input_contract / output_contract
budget_before/after / latency / retry_count
execution_status / degradation_status / answer_status
reason_code / evidence_refs
adaptive_candidate_policy_id / score_calibration_ids
probe_initial/final/max / best_scores / dynamic_thresholds
qualified_count / scheduled_count / truncation_status
```

预处理和查询 trace 必须能双向完成以下链路，任一断链都视为 provenance 缺陷：

```text
EventOccurrence revision
→ occurrence_members
→ ActionObservation
→ AnalysisWindow / OriginalPtsMapping
→ ProcessingShard
→ SegmentPlan / ProcessingPolicySnapshot
→ OriginalVideoRevision
```

还必须从 occurrence 到支持/反对 EvidenceSpan、根证据族、源帧/音频/文本 artifact、模型与
index generation，并从最终答案 claim 反向解析到 SufficiencyDecision 和 occurrence revision。
不得记录模型私有思维链，只记录结构化 Decision 类别、Action、Observation、reason code
和可复算的确定性决策输入。

### 10.3 错误分类与否定语义

错误分类必须分开：

| 维度 | 状态/示例 | 是否可作语义结论 |
|---|---|---|
| 阶段执行 | `pending/running/succeeded/failed_retryable/failed_terminal/cancelled` | 只有 succeeded 允许继续校验，不能直接证明事件 |
| Provider | `provider_unavailable/timeout/rate_limited` | 否，只形成技术缺口 |
| 索引/覆盖 | `searched_complete/not_indexed/partial/degraded_retrieval/projection_pending` | 只有无 gap 的 searched_complete 可支持受限否定 |
| 一致性 | `stale/invalid/revision_mismatch/timeline_mismatch/orphaned` | 否，必须拒绝使用或恢复 |
| Agent | `agent_model_unavailable/causal_capability_unavailable/permission_denied` | 否，返回结构化技术终态 |
| 预算 | `budget_exhausted/deadline_exceeded` | 否；可根据已有证据受限回答或 unresolved |
| 语义 | `localization_unavailable/candidate_unverified/insufficient_evidence/evidence_conflict` | 只能 unresolved/limitations，不能补全 |
| 回答 | `answered/answered_with_limitations/unresolved` | 由 final gate 决定 |

任何错误都不能转换为 `event_absent`，除非执行模式为 `existence/exhaustive` 且覆盖范围完整、验证正常完成并明确排除。

终态转换规则：

```text
provider_unavailable/not_indexed/partial/budget_exhausted/stale/invalid/orphaned
  -X-> event_absent

searched_complete + gap_ranges=[] + verifier 正常完成 + existence/exhaustive
  -> event_absent（仅限实际覆盖区间）
```

## 11. 风险、降级与回滚控制

| 风险 | 触发信号 | 预防/检测 | 降级或回滚 |
|---|---|---|---|
| 抽帧策略名和真实算法不一致 | 请求 `fps_change` 但 trace 显示 CurveStream；profile hash 不变 | 生产 schema 只允许两个算法名；执行结果写 effective strategy；策略契约测试 | 阻断该 revision 发布；回滚到上一已验证 profile，不静默改写 |
| stream-copy/VFR/B-frame 时间漂移 | PTS 非单调、p95 mapping error 超门槛、关键帧 seek 偏移 | decoder PTS 映射、mapping version、CFR/VFR 基准视频、误差指标 | observation 标 invalid/stale；重转码或重建 mapping；不得给精确时间答案 |
| 滑窗桥接导致多次动作误合并 | occurrence 时长异常、首尾成员不兼容、collapse ratio 突增 | complete-link/medoid、最大跨度、生命周期/硬切 gate、pairwise trace | 生成新 clustering revision 拆簇；旧 occurrence 标 stale，不覆盖历史 |
| 跨 shard 动作被错误拆分 | shard 边界附近 occurrence 数异常、跨 shard rate 过低 | AnalysisWindow 上下文、轨迹/主体/状态连续性、边界专项矩阵 | 扩大有界上下文或更换 merge profile；不把 shard 当事件边界 |
| Embedding 相似度被误当事实/原因 | 未有 VerificationAggregate 即出现 confirmed/causal claim | ToolRole 白名单、输出 schema 禁止事实字段、before_final_answer claim audit | 立即关闭 embedding 扩展 flag；保留 locator→verify 基础路径或 unresolved |
| canonical 工具缺失或测试假工具掩盖生产缺口 | 生产 registry role 不完整、测试仅动态注入通过 | 真实 `assemble_tool_pool()` 契约测试、provider health 与 role preflight | causal 查询失败关闭为 `causal_capability_unavailable`，不退回无门禁回答 |
| 多视频并发耗尽 GPU/CPU/IO | 队列增长、lease 超时、OOM、磁盘拥塞 | 租户公平、资源 semaphore、背压、deadline、长调用 heartbeat | 降低 shard/video 并发；暂停低优先 ingestion；单 job 隔离重试 |
| revision/cache 串写或孤儿数据 | CAS 冲突、stale rejection 增长、对象/向量无引用 | revision 隔离目录、profile hash、引用计数、向量 reconciliation、GC 审计 | 停止 active pointer 切换；回滚上一 revision；异步清理孤儿，不删 canonical lineage |
| 向量后端 scope/维度错误 | 维度不一致、租户内召回下降、跨租户候选 | 维度失败关闭、tenant/video 分区、encoder/index generation 门禁、ACL 测试 | 仅切换到同契约、已发布且健康的 Milvus generation/collection，或继续服务旧 active `base_index_revision`；否则失败关闭，禁止回退 SQLite/LEANN，也不得全局召回后靠末端过滤兜底 |
| 长视频成本和延迟失控 | windows/shards 比例、抽帧数、聚类耗时显著上升 | 一次轻扫、智能边界、max_frames、预算、分阶段 readiness | 保留已完成 checkpoint；受限回答只披露 coverage，不宣称全视频完整 |
| provider/索引技术失败被渲染为“未发生” | 空结果伴随 provider error 或 gap，答案却为否定 | 错误分类、coverage 原子区间、否定语义测试 | 强制 `unresolved/answered_with_limitations`；只有 exhaustive complete 才可受限否定 |
| 回放媒体时间与真实事件时间混淆 | replay occurrence 被去重、媒体顺序被当 event_time | EventOccurrence/CanonicalEvent 分层、event_time source/precision | 回答媒体出现时间；真实事件时间未知时明确未知，阻断关键因果边 |

Feature flag 必须能独立关闭新预处理、新向量扩展、新 occurrence 聚类、新 causal controller
和在线媒体增强，但关闭只停止新流量，不删除已经发布的 revision、Observation、Occurrence、
Evidence 或 trace。运行中查询始终完成其冻结 snapshot，不能中途切换新旧链路。

## 12. 发布门禁与 Definition of Done

### 12.1 本方案文档门禁

在进入源码实施前，本方案必须满足：

1. 主 Agent、工具角色、状态转移和最终门禁责任没有重叠；
2. 真实工具池与测试工具池使用同一 canonical facade 契约；
3. embedding 的可选性和服务端强制条件已明确；
4. `basic_ready`、revision、snapshot、PTS 和 provenance 全部可追溯；
5. 多视频并发、取消、恢复和资源限流有独立验收；
6. 普通 QA、existence、exhaustive 和 causal QA 的路径边界清晰；
7. 任何不充分证据都能稳定返回结构化 unresolved，而不是模型自由发挥；
8. query-only fallback、动态候选阈值与验证、`K_probe/K_cap` 资源边界、BoundaryRefiner、按问题类型搜索顺序均有代码级状态和测试；
9. processing shard、semantic event、CanonicalEvent、EventOccurrence 和全局 PTS 映射不混用；
10. append-only ledger、orphan 恢复、replay 与 reexecute 语义无歧义；
11. 18 项验收矩阵的六个必需字段完整，指标、风险和阶段均能交叉引用；
12. PostgreSQL/Milvus/对象存储职责、`EmbeddingRecord` 到物理向量映射、manifest readiness 和 `base_index_revision` CAS 发布无歧义；
13. 原始 Query + Retrieval Seed 双路召回、独立排名、兼容性门禁、occurrence 聚类和 capped seed 票均有确定性契约；
14. 方案评审通过后，再将 Phase 0–5 转成逐任务 TDD 实施计划；本阶段不写实现代码。

### 12.2 未来实现发布 DoD

未来代码只有同时满足以下条件，才能声明合并与因果能力完成：

1. XiheVideo `AgentService + QueryEngine` 是唯一生产 Agent 和答案出口；XiHeRAG Agent/答案循环未迁入。
2. 因果查询第一个有效外部工具属于 localization，或 fresh cached anchor 跳过原因可回放。
3. 因果/动作 localization-first 路径的 `expand_similar_occurrences` 没有合格 Retrieval Seed 时 handler 调用次数为 0；调用时必须保留冻结原始 Query 与 Seed 的独立召回/排名，且永远不能写 confirmed/causal fields。
4. 固定 Top-K 不作为候选相关性定义；每个 Query/Seed/通道分别完成分数校准、相对最佳分动态阈值和绝对质量下限判断，probe 截断可见，阈值外候选不得为凑数进入验证。
5. canonical 工具在真实生产 registry 注册，测试不依赖仅测试可见的动态假工具。
6. `check_causal_sufficiency` 与 `before_final_answer` 由代码执行；缺字段、缺 coverage 或冲突时失败关闭。
7. 每个媒体 revision 只执行一次逻辑轻扫；正式抽帧不重新扫描完整视频；轻扫运动峰值使用
   视频内 P95/robust-z、自适应峰值分组和可追踪降级，且不读取正式抽帧 `change_threshold`。
8. `fps_change` 与 `curvestream` 可按任务真实切换；queue/max/profile hash/checkpoint 失效规则通过。
9. ProcessingShard 连续、无重叠、无缺口；AnalysisWindow 可重叠但不泄漏为事件边界。
10. CFR/VFR/B-frame/stream-copy 的 local→global PTS 映射单调、可追踪并满足冻结误差阈值。
11. 原始 ActionObservation append-only 保存；重试幂等且 occurrence 仍能追踪所有成员。
12. complete-link/medoid 和 ActionMergeProfile 阻止桥接；主体、客体、轨迹、生命周期、硬切和 replay gate 均生效。
13. 连续动作跨两个、三个以上或更多 shard 时只生成一个 occurrence；真实多次动作和不同主体生成多个 occurrence。
14. Verifier 不写时间，BoundaryRefiner 不写语义；越权输出整批失败关闭。
15. 用户答案只使用 confirmed fresh EventOccurrence 的原视频全局时间；粗边界使用“约在”，DisplaySpan 不改变 ResultSpan。
16. EventOccurrence 与 CanonicalEvent 正确处理回放；event_time 未知时不从媒体顺序推断。
17. 多视频/多 shard 并发具备租户公平、资源限流、heartbeat、取消、重试幂等、故障隔离和 revision CAS。
18. §10.1 定义的全部强制指标和完整 trace 可用；任一最终 claim 能反向追踪到 OriginalVideoRevision。
19. §9.1 的 18 项矩阵、额外 ReAct/registry/preprocess/concurrency/retrieval/flag 回归全部通过，且 revision 清理后无本地或远端孤儿派生数据。
20. 生产实际浮点向量只保存在 Milvus；PostgreSQL 只保存 canonical evidence、EmbeddingRecord、映射、manifest、revision、状态和血缘，对象存储只保存媒体/证据文件。
21. 每个 active `base_index_revision` 都能证明 PostgreSQL manifest 与 Milvus generation 在模型、维度、归一化、metric、schema、过滤字段、行数、checksum 和可查询性上完全一致；失败时继续服务旧 revision。

## 13. 默认决策（无需再次讨论即可进入下一阶段）

- 主 Agent：XiheVideo `AgentService + QueryEngine`。
- 向量能力：XiHeRAG 算法思想进入无答案权的 `EmbeddingRetrievalService`，只通过
  `search_video_embeddings/expand_similar_occurrences` canonical tools 接入主 Agent。
- 生产向量存储：PostgreSQL 保存 canonical evidence、EmbeddingRecord、索引清单、版本、状态和血缘；Milvus 保存实际浮点向量、ANN 索引和召回前置过滤字段；对象存储保存原视频与证据文件。SQLite/LEANN 仅限本地开发、测试或离线实验，Milvus 故障时不允许生产降级写回。
- 因果路线：工具初定位硬门禁；embedding 由模型选择、服务端校验。
- occurrence 扩展：因果和动作查询使用 `QuerySnapshot` 冻结的原始 Query + 合格 Retrieval Seed 分别召回，经时间聚类、根证据折叠、Family-aware RRF 和 capped seed 票生成 CandidateSpan；rewrite 不替代原始 Query，Seed 不替代验证。
- 候选决策：不再固定保留 Top-K。Query、每个 Seed 和每个模态分别校准分数，使用
  `dynamic_threshold=max(absolute_score_floor, best_score*relative_score_ratio)` 选出合格范围；
  `K_probe` 仅控制有界预召回并允许在阈值未越界时扩展，`K_cap` 仅控制验证资源，二者都
  不得强制凑满候选。阈值、最高分、校准器、probe/truncation 和未调度候选必须可回放。
- 抽帧：任务创建时只选择 `fps_change` 或 `curvestream`，快照冻结完整参数、profile hash
  和算法版本；provider 不得静默强制 CurveStream，`xiherag/auto/hybrid` 不是本期生产枚举。
- 扫描：切分前一次轻量扫描；默认使用 `motion_peak_method=optical_flow_mean`，同时支持
  显式配置的 `normalized_gray_diff`；默认 `motion_peak_percentile=0.95`、
  `motion_peak_z_threshold=3.0`、`motion_peak_min_distance_seconds=2`、
  `motion_peak_merge_window_seconds=1`。正式抽帧的 `change_threshold` 不参与轻扫峰值判定。
- 并发：租户公平 + 资源池 + 单视频隔离。
- 定位失败：无候选与动态合格候选集全部未确认共享一次 query-only fallback；仍失败则 unresolved。
- 验证：Verifier 只判语义，BoundaryRefiner 只修时间。
- 搜索顺序：由 question_kind 冻结，cause 才是 before-first。
- 回放：默认不重调 provider；显式重执行创建新 run_id。
- 失败：准确性优先、失败关闭、有界重试、显式披露。
- 交付：先方案评审，再实施计划，再分阶段落地；本轮不提交源码。
