# 问答拒答与延迟排查

日期：2026-10-12，Asia/Shanghai。范围：当前项目根目录的代码、
`data/application.sqlite3`、持久化工具观察和服务日志。

本轮只排查，没有修改生产代码、既有问答、证据、模型配置或数据库位置，
没有重新调用远程模型。诊断程序以 SQLite `mode=ro` 读取应用数据库；
磁盘测试仅创建独立的微型测试库。检查时 8765 没有监听进程，未自动重启服务。

## 结论

不是单一的“大模型无法回答”，而是以下问题叠加：

1. 正常的采样/时间精度限制与阻断回答的缺失统一放进 `gaps`，界面统一叫“证据缺口”。
2. 服务失败、未完成索引和内容证据不足都可变成 `unresolved`，没有清晰区分失败类别。
3. 当前应用的视频证据稀疏，缺少按问题补充分析的闭环，因果问题容易在目标事件核验阶段终止。
4. 最慢真实请求的 91.4% 时间发生在首次问答模型调用前。HDD 上高频同步持久化是重点瓶颈，不能把这些时间都算作模型推理。
5. 日志没有覆盖每次数据库提交、对象读写、Milvus 建连和模型 HTTP 耗时，无法从旧 trace 精确还原所有子步骤。

## 实际记录

当前数据库共有 7 条问题，4 条回答成功、3 条 unresolved，并非全部拒答。
但全部记录的 `gaps` 均非空，所以每条都会显示“证据缺口”。

| 问题/记录 | 耗时 | 真实状态 |
| --- | ---: | --- |
| 开头是什么颜色 `11f487...` | 33.594 秒 | 成功，附采样/概括范围/粗边界限制 |
| 后面是什么颜色 `da4f2c...` | 39.480 秒 | 成功，附相同限制 |
| What caused the color to change? `fb829d...` | 31.745 秒 | 核心 `provider_unavailable`，应用却是 unresolved，job completed |
| 为什么画面由蓝色变成黄色？ `91f24f...` | 101.941 秒 | 核心 `failed_terminal/candidate_unverified`，应用 unresolved |
| 视频开始时画面中有什么？ `fdc305...` | 128.327 秒 | 成功，附画面时间引用 |
| 什么时候变成了蓝色 `c47d52...` | 16.565 秒 | 选择了分析失败的 `851bcd...` 视频，`index_not_ready`，没有运行/模型调用 |
| 什么时候出现了红色方块 `09daea...` | 297.196 秒 | 成功，回答“约 4-5 秒”，附采样/粗边界限制 |

最后两条为交付后的实际使用记录。英文问题的模型 `invalid_response` 曾在交付
验收中观察到；当前数据库能直接确认的是上层 `provider_unavailable`，不能仅凭
这份 trace 进一步断言底层是超时、格式错误还是其他服务错误。

## 为什么都有“证据缺口”

- `app/ingestion.py:626` 为导入视频设置 `bounded_frame_sampling`、
  `occurrence_verification_pending`；后者在确认事件后移除，前者仍保留。
- `query/workflow.py:152` 把视频层 gaps 直接带入每次问题。
- `query/causal/answer_renderer.py:112` 为普通描述答案加入
  `bounded_video_summary`，`:221` 为粗边界答案加入 `coarse_boundary`。
- `app/query_service.py:291` 把 `answered_with_limitations` 压缩为外层
  `succeeded`，应用问答记录未单独保存这一更细的答案状态。
- `app/static/views.js:197` 只要 gaps 非空就绘制同名区域，没有区分
  “答案适用范围”“精度限制”“未找到证据”和“服务异常”。

因此“已完成”与“证据缺口”可以同时出现。保留限制本身是正确的，
但当前统一命名和状态压缩会让正常可用答案看起来也像失败。

## 为什么反复出现固定拒答

`query/causal/answer_renderer.py:83` 的 `unresolved_text()` 是固定文案，
不是模型每次恰好回答同一句话。`query/workflow.py:462` 捕获不同 ContractError
之后统一调用 `controller.unresolved()`；应用再按 answer envelope 的状态映射
结果。因此服务异常也可以显示“现有证据不足”，隐藏技术失败类别。

另有入口缺陷：`app/static/app.js:54` 仅检查选中视频和登录状态，未检查
视频 ready；`app/api.py:590` 仅检查视频存在，即创建查询和 job。已分析失败
的视频因此仍可提问，之后才发现没有索引。`c47d52...` 正是这一分支。

### 证据采集和核验的限制

`app/preprocessing_adapter.py:117` 使用 `max(2 秒, 视频长度/120)` 抽样，
最多 120 帧。后续动态策略只能在这些有限样本中选择，并未重新解码缺失时段。
两段 6 秒测试视频各保留 3 帧，视觉证据区间仅为：
`0-100ms`、`2000-2100ms`、`4000-4100ms`。
这些是实际采样帧的有效区间，不是整个视频已经逐帧检查过的证明。

`app/query_providers.py:266` 的独立核验每个候选最多检查 8 张目标图。
`:329` 按引用的帧区间计算覆盖，宽候选如果跨过未采样时段就无法确认全段。
这防止了伪造完整覆盖，但需要补采样/缩小候选来恢复可回答性。
`app/query_service.py:149` 同时关闭了 `boundary_refinement_enabled` 与
`media_enrichment_enabled`；`:145` 只载入已有证据，没有按问题追加原视频分析。

此外，候选验证只从有图片的行建立目标观察（`query_providers.py:277`）。
ASR 文本虽然入库并参与检索，当前仍没有独立的音频/转写目标核验路径。
音频问题不能据此视作已经完成多模态验证。这是代码层限制，当前 7 条记录
不足以统计它对实际语音问题的影响。

### 颜色变化因果问题的真实失败阶段

`91f24f...` 的持久化工具观察显示：

1. 定位返回空 `localization_observations` 和 `no_observations`。
2. 向量兜底返回 3 个候选，coverage 为 partial。
3. 核验看到蓝色/黄色的静态帧，却以“没有可见的原因/机制”为由返回 unresolved。
4. 最终 `candidate_unverified`；没有执行 `search_temporal_evidence` 或
   `retrieve_causal_evidence`，也没有进入正常的因果充分性判定路径。

核验提示词（`app/query_providers.py:293`）携带完整“为什么”问题，容易把
“先确认目标事件”和“之后解释事件原因”混在一起。保存的模型观察已经出现了
这种混淆。应拆开目标事件与原因的核验职责，再验证真实数据上的效果。
但当前纯色测试视频确实没有展示变色的真实原因，修复后仍不应编造因果解释。

## 297 秒耗在哪里

请求：`09daeab2c94640a99a046f712bc76d63`。
用户问题创建于北京时间 2026-10-11 19:45:35.061774，
答案保存于 19:50:32.257510。

| 区间 | 秒 | 能确认的边界 |
| --- | ---: | --- |
| 问题创建至运行 started_at | 121.051 | job 创建、调度、读证据、运行注册/写库等；没有问答模型调用 |
| 运行 started_at 至首条 intent_ready | 128.021 | 冻结运行配置、写 query run_id、Milvus runtime 构造、证据清单读写等；无问答模型调用 |
| intent_ready 至 anchor_localize | 22.607 | 本地 trace 写入和阶段转换；不调用模型 |
| locate_video_candidates 工具 | 9.662 | 定位模型加工具封装/观察持久化，非纯 HTTP 秒数 |
| verify_video_candidate 工具 | 7.872 | 视觉核验加工具封装/观察持久化，非纯 HTTP 秒数 |
| 其他 | 7.983 | 3 次 Agent 动作选择、阶段/候选操作、最终落库等 |
| 合计 | 297.196 | 首次问答模型调用之前约 271.679 秒，占 91.4% |

该请求实际选择 `skip_embedding`，没有执行向量搜索工具，故不能把 5 分钟归因
于向量 ANN 检索。它仍会提前构造 Milvus runtime，建连与元数据工作没有独立
计时，不能完全排除对初始化延迟的贡献。

当前 `propose()`（`query/workflow.py:175`）即使 `allowed_actions` 只有一个
动作也会请求 Agent，核验候选是串行循环。正常的 33-40 秒示例也需要多次
串行模型调用；这些是可优化开销，但不是这条异常慢请求的主要时间。

### 磁盘证据

应用 SQLite 和 objects 仍在 E: HDD，`journal_mode=wal`、`synchronous=2/FULL`。
`runtime/repository.py:141` 每个 runtime 写事务执行 `BEGIN IMMEDIATE` 和提交；
`:509` 每条 transcript 分别提交。`StoredEvidence.manifest()` 逐个读对象和注册
active reference，`filesystem_store.py:154` 写对象执行 fsync。小量数据也会产生
许多同步 I/O，并非只有大文件上传才受磁盘影响。

本轮相同设置、相同 1KB 写入、各 20 次独立提交的微测试：

| 位置 | 提交总耗时 | 单次中位数 | 单次最大 |
| --- | ---: | ---: | ---: |
| C: Samsung SSD | 0.068 秒 | 3.37 ms | 4.43 ms |
| E: ST2000DM005 HDD | 2.701 秒 | 128.63 ms | 392.16 ms |

中位数相差约 38 倍。采样时 E: 磁盘队列为 6，C: 为 0。
这是新的环境佐证，不是对昨天 297 秒的逐调用重放。历史 trace 可以确认本地
非模型路径出现 22.5 秒长停顿，但没有 OS 历史计数器/提交级计时，不能把全部
271.7 秒精确归给 SQLite、fsync 或 Milvus 某一个调用。

此前把 etcd 放到 SSD 解决了 Milvus lease/fsync 问题，**没有同时移动主应用
SQLite 和对象审计文件**，所以主应用 I/O 问题仍然存在。

## 建议修复顺序

1. 补上请求接收、job 领取、证据加载、每次 DB commit、对象读写、Milvus 建连、
   每个模型请求的 monotonic 计时；显示实际阶段，而非一直“正在处理”。
2. 分离元数据库和大媒体目录配置，把事务/审计热点放到 SSD；保留 FULL 持久化
   和安全校验，减少可批处理的重复提交。使用相同视频问题做前后延迟比较。
3. 保留更细的答案状态与拒答原因：有局限的成功、未分析、模型错误、无相关证据、
   因果证据不足分别表达；未 ready 的视频在 API/UI 就阻止提问。
4. 为宽候选/变化事件做按需补帧和边界细化，分离“目标事件确认”与“原因核验”，
   补全转写证据的验证路径，不能靠删除 gaps 或放宽证据门控来提高回答率。
5. 对无实际选择的动作消除额外模型往返；保留真正需要模型决策的 ReAct 步骤，
   之后再考虑有预算和取消边界的核验并发。

## 验证与边界

针对现有行为的定向回归：**12 passed, 54 deselected**，40.79 秒。
命令覆盖 not-ready、source gaps、wide/sparse verification、transcript candidates
和 provider failure；报告为 `qa-diagnosis-focused-20261012.xml`。
这些测试验证当前行为存在且可重复，不代表上述体验问题已修复。

详细原始记录在 ignored `data/qa-diagnosis-20261012.json`；磁盘测试结果在
`data/qa-disk-benchmark-20261012.json`。未打印或写入报告任何服务凭据。
此前 1893 项集成测试证明了契约/恢复/适配器链路，但不等于真实使用延迟、
模型语义准确率和状态文案已经达到验收标准。
