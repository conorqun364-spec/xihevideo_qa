# Phase 3D 生产向量索引与 Query+Seed 检索实施计划

> **Standalone implementation override:** 本阶段在 `E:\code\my\_code\xihevideo_causal_qa` 内实施；旧 XiheVideo/XiHeRAG 仓库保持只读。
>
> **For agentic workers:** 本阶段只能消费 Phase 3A 的 immutable revision/PTS 和 Phase 3C 的 fresh evidence/occurrence；它不实现 Agent 答案循环，也不把相似度当作事实。实际浮点向量必须写入 Milvus，PostgreSQL 只保存逻辑记录、manifest、版本、状态和血缘。

**Goal:** 建立可发布、可校验、可回滚的多模态向量索引，并提供无答案权的 `EmbeddingRetrievalService`，支持原始 Query 与 Retrieval Seed 独立编码、召回、校准、动态候选扩展和 occurrence 级融合。

**Architecture:** `EvidenceProjector → Sparse/Embedding Indexer → PostgreSQL EmbeddingRecord + vector_index_entries → Milvus collection/partition → IndexManifest → BaseIndexRevision CAS`。查询侧先完成可信 scope/generation 过滤，再分别执行 Query branch 和 Seed branch，按各自 similarity contract 校准与 relative-to-best 选取，时间聚类和 root evidence folding 后以 Query 主干 + capped seed rank vote 输出 `CandidateSpan`；验证和因果由 Phase 2 负责。

**Tech Stack:** Python、现有 XiHeRAG embedding/provider 算法适配、Milvus SDK/HTTP、PostgreSQL repository、对象存储、pytest、offline recall fixtures、digest/CAS 校验。

## Global Constraints

**2026-10-07 implementation mapping:** `retrieval/composition.py::VectorIndexRuntime`
binds the evidence indexer, Milvus SDK, metadata repository and Phase 0 authorities.
Only explicit encoder/artifact providers are accepted. The optional real-server
test is `tests/indexing/test_live_milvus.py`; scoped local and live verification
is recorded in `.superpowers/sdd/batch5-report.md`. SQLite remains the local metadata
adapter, and production PostgreSQL acceptance is a separate Phase 5 gate.

- PostgreSQL：保存 `EmbeddingRecord`、`vector_index_entries`、`index_manifests`、`base_index_revisions`、evidence lineage、状态和版本；禁止实际 float vector 数组。
- Milvus：保存实际浮点向量、ANN index、generation 和召回前过滤字段；未登记的孤儿向量不可查询。
- 对象存储：保存原视频、片段、帧、音频和 evidence artifact；不作为向量/状态权威。
- 每个 ready `EmbeddingRecord` 必须精确映射一个同 generation 的 Milvus primary key；任何缺失、重复、维度或 digest 不一致都失败关闭。
- ANN 召回前必须过滤 tenant/organization/video/revision/timeline/channel/model/contract/generation/status；不能全局召回后再末端过滤。
- Query 与每个 Retrieval Seed 必须分别编码、分别召回、分别保存 raw/calibrated score 和 rank；rewrite 不得替代原始 Query。
- 固定 Top-K 只能控制资源；实际合格候选由绝对下限和 `max(floor,best*ratio)` 决定，probe 截断必须可见。
- Milvus 不可用、projection pending 或 generation 未 ready 时，不写回 SQLite/LEANN/local sidecar；继续旧 active generation、locator seed 验证或 unresolved。
- Phase 3D 不创建 confirmed occurrence、不调用 `verify_candidate`、不生成答案。

## 前置依赖与非目标

**前置依赖：** Phase 0、3A、3C；Phase 1 的 embedding facade contract。主计划 §3.7、§6.4、§7.3、§9.6、§10.1、§11、§12.2。

**非目标：** 不修改 QueryEngine 状态机、causal sufficiency、抽帧/扫描、occurrence 聚合、Agent Runtime 或生产回滚策略（Phase 2、3B、3C、4A、5 负责）。

**Migration ownership:** Phase 3D 独占 `src\xihevideo_causal_qa\migrations\0006_vector_index.sql`，持久化集中在 `storage\index_repository.py`；不得修改既有 migration 或将实际浮点向量写入元数据表。

## 文件责任地图

| 责任 | Create | Modify | Test |
|---|---|---|---|
| embedding records | `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\retrieval\records.py` | `src\xihevideo_causal_qa\storage\index_repository.py`、`migrations\0006_vector_index.sql` | `tests\indexing\test_embedding_records.py` |
| Milvus adapter | `src\xihevideo_causal_qa\retrieval\milvus_store.py`、`milvus_schema.py` | `src\xihevideo_causal_qa\config.py` | `tests\indexing\test_milvus_store.py` |
| Indexer/manifest | `src\xihevideo_causal_qa\retrieval\indexer.py`、`manifest.py`、`generation.py` | `src\xihevideo_causal_qa\services\revision_service.py` | `tests\indexing\test_index_manifest.py`、`test_generation_cas.py` |
| Encoder/calibration | `src\xihevideo_causal_qa\retrieval\encoders.py`、`score_calibration.py`、`candidate_policy.py` | provider adapter | `tests\retrieval\test_score_calibration.py`、`test_candidate_policy.py` |
| Retrieval service | `src\xihevideo_causal_qa\services\embedding_retrieval_service.py`、`src\xihevideo_causal_qa\retrieval\fusion.py` | `src\xihevideo_causal_qa\tools\causal\embedding_facade.py` | `tests\retrieval\test_query_seed_retrieval.py`、`test_retrieval_scope.py` |
| offline/health | `src\xihevideo_causal_qa\retrieval\reconciliation.py` | `src\xihevideo_causal_qa\runtime\telemetry.py` | `tests\indexing\test_reconciliation.py` |

## Interfaces

```text
write_embedding_record(evidence, encoder_contract) -> EmbeddingRecord
project_vector(record, vector_payload) -> ProjectionResult
build_index_generation(revision_id, evidence_scope, index_profile) -> IndexBuild
validate_index_manifest(manifest_id) -> ManifestValidation
publish_base_index_revision(generation_id, expected_active) -> PublishResult
embed_original_query(snapshot, channel_contract) -> QueryEmbedding
resolve_seed_embeddings(seed_spans, channel_contract) -> tuple[SeedEmbedding, ...]
search_query_channels(scope, embeddings, policy) -> QueryHitList
search_seed_channels(scope, seed_embeddings, policy) -> SeedHitList
cluster_and_fuse_occurrences(query_hits, seed_hits, fusion_profile) -> CandidateSearchResult
```

Milvus collection的必需字段至少包含 `vector`、`milvus_primary_key`、`tenant_id`、`organization_id`、`video_id`、`original_video_revision_id`、`timeline_version`、`evidence_id`、`root_evidence_family_id`、`channel`、`encoder_id/version`、`similarity_contract_id`、`index_generation`、`status` 和时间范围字段。PostgreSQL 映射必须保存同一字段的 canonical 值及 checksum/digest。

## 实施任务

### Task 3D.1：建立 EmbeddingRecord、vector_index_entries 和存储映射

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\retrieval\records.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\storage\index_repository.py`、`migrations\0006_vector_index.sql`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\indexing\test_embedding_records.py`

**Interfaces:**

```text
create_embedding_record(evidence, contract, generation) -> EmbeddingRecord
bind_vector_primary_key(record_id, milvus_primary_key, generation) -> VectorIndexEntry
get_ready_records(scope, generation) -> tuple[EmbeddingRecord, ...]
```

- [ ] Step 1: 写测试断言 PostgreSQL model 不存在 `vector` 数组字段，record 只有 Milvus key/metadata/provenance。
- [ ] Step 2: 写 generation、scope、model/dimension/normalization/metric 不一致、重复 key、孤儿 key 的失败测试。
- [ ] Step 3: 实现 `embedding_records`、`vector_index_entries` 的 schema、唯一键和状态（`pending|projecting|ready|stale|invalid|projection_pending`）。
- [ ] Step 4: 运行 `pytest tests/indexing/test_embedding_records.py -q`，确认映射与 stale/invalid 语义。
- [ ] Step 5: 提交 schema/migration 变更并记录 migration version。

失败/降级/回滚：缺 Milvus primary key 的 record 只能 `projection_pending`，不可被查询；重复/孤儿映射失败关闭，不删除其他 generation。

### Task 3D.2：实现 Milvus collection schema、写入和 scoped ANN

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\retrieval\milvus_schema.py`、`milvus_store.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\config.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\indexing\test_milvus_store.py`、`tests\retrieval\test_retrieval_scope.py`

**Interfaces:**

```text
ensure_collection(schema: MilvusSchema) -> CollectionRef
upsert_vectors(generation, rows) -> UpsertReport
search_vectors(generation, query_vector, filters, probe) -> tuple[MilvusHit, ...]
health_check(generation) -> MilvusHealth
```

- [ ] Step 1: 用 fake Milvus client 写字段、维度、metric、partition/generation 和 filter expression 测试。
- [ ] Step 2: 实现 collection/partition schema、vector upsert、flush/load、ANN search 和 queryability health。
- [ ] Step 3: 验证 tenant/video/revision/timeline/channel/model/contract/generation/status 在 ANN 前应用；禁止末端才过滤。
- [ ] Step 4: 测试 dimension mismatch、non-finite vector、Milvus timeout、collection not loaded 和 cross-tenant hit。
- [ ] Step 5: 运行 `pytest tests/indexing/test_milvus_store.py tests/retrieval/test_retrieval_scope.py -q`。

失败/降级/回滚：Milvus unavailable/timeout/不一致返回明确 health failure；不写 SQLite/LEANN、PostgreSQL vector array 或 unscoped fallback。旧 active generation 仍可读。

### Task 3D.3：实现多模态 encoder、EvidenceRecord projection 和 indexer

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\retrieval\encoders.py`、`indexer.py`
- Modify: `src\xihevideo_causal_qa\services\embedding_retrieval_service.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\indexing\test_indexer_projection.py`

**Interfaces:**

```text
encode_evidence(evidence, contract) -> EncodedVector
index_evidence_revision(revision_id, evidence_ids, generation) -> IndexBuild
```

- [ ] Step 1: 为 frame_visual、text、audio/ASR/OCR、action observation 建立 encoder contract fixture，记录 model/version/dimension/normalization/metric。
- [ ] Step 2: 实现证据输入校验、向量生成、Milvus upsert 和 PostgreSQL mapping 写入顺序：先 staging projection，再验证后 ready。
- [ ] Step 3: 测试重复 evidence、provider retry、non-finite output、encoder unavailable 和 source artifact missing。
- [ ] Step 4: 验证未确认 observation 不被当作 confirmed evidence；indexer 只接受 Phase 3C fresh evidence/occurrence lineage。
- [ ] Step 5: 运行 `pytest tests/indexing/test_indexer_projection.py -q`，检查幂等键不会重复写向量。

失败/降级/回滚：编码或写入失败标 `projection_pending/failed_retryable`；不删除已存在的旧 generation，也不把部分写入标 ready。

### Task 3D.4：实现 index_manifests、generation validation 和 base_index_revision CAS

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\retrieval\manifest.py`、`generation.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\services\revision_service.py`、`repository.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\indexing\test_index_manifest.py`、`test_generation_cas.py`

**Interfaces:**

```text
build_index_manifest(generation_id) -> IndexManifest
validate_index_manifest(manifest_id) -> ManifestValidation
publish_base_index_revision(generation_id, expected_active) -> PublishResult
```

- [ ] Step 1: 写 manifest 测试，覆盖 row count、content digest、schema/metric、dimension、normalization、filter fields、queryability 和 generation 一致。
- [ ] Step 2: 实现 `index_manifests` 与 `base_index_revisions` 状态机：`building → validating → ready|failed`，active pointer 走 CAS。
- [ ] Step 3: 测试 Milvus row 缺失/重复、PostgreSQL orphan mapping、digest mismatch、query health failed 和 CAS conflict。
- [ ] Step 4: 验证新 generation 失败时旧 active generation 继续服务，staging 向量进入可回收但有 lineage 的状态。
- [ ] Step 5: 运行 `pytest tests/indexing/test_index_manifest.py tests/indexing/test_generation_cas.py -q`。

失败/降级/回滚：manifest 不 ready 不能被 `EmbeddingRetrievalService` 使用；CAS 失败不切换 active；清理前执行 reconciliation，禁止删除历史 active generation。

### Task 3D.5：实现分支内 score calibration 与动态候选策略

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\retrieval\score_calibration.py`、`candidate_policy.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\retrieval\test_score_calibration.py`、`test_candidate_policy.py`

**Interfaces:**

```text
calibrate_score(raw_score, calibration_contract) -> float
select_dynamic_candidates(hits, policy) -> BranchEligibility
expand_probe_if_needed(hits, policy) -> ProbeDecision
```

- [ ] Step 1: 测试 cosine、inner product、L2 distance 只能由匹配 contract 转成 `[0,1]` 的越大越相似分数；缺 contract/non-finite 必须失败。
- [ ] Step 2: 实现 `best_score`、`absolute_score_floor`、`relative_score_ratio`、probe growth、hard max、stable tie-break。
- [ ] Step 3: 测试最高分低于 floor 返回零合格候选；末位仍达阈值时继续 probe；达到 max 标 `qualified_range_incomplete`。
- [ ] Step 4: 测试 branch cap/verification cap 只截断资源并记录 `qualified_but_not_scheduled`，不改变语义否定。
- [ ] Step 5: 运行两组测试并保存 policy/calibration IDs 到 trace。

失败/降级/回滚：不能校准的 branch 失败关闭；禁止直接对 raw cosine/distance 乘 ratio；所有 branch 失败时返回 degraded/unresolved，不是 no occurrence。

### Task 3D.6：实现原始 Query + Retrieval Seed 独立召回和 occurrence 融合

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\retrieval\fusion.py`
- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\services\embedding_retrieval_service.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\retrieval\test_query_seed_retrieval.py`

**Interfaces:**

```text
embed_original_query(snapshot, channel_contract) -> QueryEmbedding
resolve_seed_embeddings(seed_spans, channel_contract) -> tuple[SeedEmbedding, ...]
search_query_channels(scope, query_embedding, policy) -> QueryHitList
search_seed_channels(scope, seed_embeddings, policy) -> SeedHitList
cluster_and_fuse_occurrences(query_hits, seed_hits, fusion_profile) -> CandidateSearchResult
```

- [ ] Step 1: 写“车辆突然停车”轨迹 fixture，断言 Query branch 和每个 Seed branch 分别编码/召回，raw/rank 字段不覆盖。
- [ ] Step 2: 实现从 `QuerySnapshot.original_user_query_text` 注入原始 Query；rewrite 仅作为附加 variant，不能覆盖原始通道。
- [ ] Step 3: 实现 seed 优先复用当前 generation 覆盖 span 的 evidence embedding；不兼容时使用允许的 SeedEncoder，否则 `seed_branch_incompatible`。
- [ ] Step 4: 实现按分支校准和动态阈值、时间聚类、root evidence folding、Family-aware Weighted RRF 和 capped `seed_rank_vote`。
- [ ] Step 5: 验证 seed branch timeout/error 保留 query candidates，多个 seed 对同一 occurrence 取最大受限贡献；输出只含 CandidateSpan/coverage/provenance。

失败/降级/回滚：无合格 seed 时上层 handler 不应被调用；有 seed 但索引不可用时保留 locator seed 或返回 degraded/unresolved；不得返回 confirmed、causal edge、answer。

### Task 3D.7：实现检索服务 scope、readiness 和 reconciliation

**Files:**

- Modify: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\services\embedding_retrieval_service.py`
- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\retrieval\reconciliation.py`
- Modify: `src\xihevideo_causal_qa\runtime\telemetry.py`
- Test: `E:\code\my\_code\xihevideo_causal_qa\tests\indexing\test_reconciliation.py`、`tests\retrieval\test_retrieval_service_integration.py`

**Interfaces:**

```text
search(scope, query_snapshot, seeds, policy) -> CandidateSearchResult
reconcile_generation(generation_id) -> ReconciliationReport
```

- [ ] Step 1: 测试 ready generation、staging generation、stale record、Milvus unavailable 和 query snapshot generation mismatch。
- [ ] Step 2: 实现服务端 trusted context 注入 tenant/revision/timeline/generation/policy，拒绝模型覆盖过滤字段。
- [ ] Step 3: 实现 query/seed branch status、coverage/gap、probe/truncation、degradation status 和 trace metrics。
- [ ] Step 4: 对账 PostgreSQL ready records 与 Milvus rows、digest、primary key、schema 和 queryability；发现孤儿只标记并进入安全清理队列。
- [ ] Step 5: 运行 `pytest tests/retrieval tests/indexing -q`，再以 Phase 1 facade fixture 运行无答案权集成测试。

失败/降级/回滚：generation 不 ready 时服务旧 active；无健康 generation 时返回 `unavailable/degraded_retrieval`，不全局召回、不写本地向量、不声称 exhaustive。

## 阶段退出门禁

- [ ] 实际浮点向量只保存在 Milvus；PostgreSQL 无 vector array，只有 `EmbeddingRecord`/mapping/manifest/revision/status/provenance。
- [ ] 每个 ready record 与同 generation Milvus primary key 一对一；无孤儿、重复、维度/metric/normalization/schema/digest 不一致。
- [ ] ANN 前完成 tenant/video/revision/timeline/channel/model/contract/generation/status 过滤。
- [ ] manifest readiness、row count、digest、queryability 和 base_index_revision CAS 可证明；新 generation 失败不影响旧 active。
- [ ] Query 与 Seed 独立编码/召回/排名；原始 Query 永远参与，rewrite 不能替代。
- [ ] 分支内 calibration、relative-to-best、absolute floor、probe 扩展/截断、时间聚类和 root folding 可回放。
- [ ] `seed_rank_vote` 有 cap，只改变候选排序，不改变 confirmed、event confidence 或 causal level。
- [ ] 没有合格 Retrieval Seed 时 expansion handler=0；所有 CandidateSpan 后续仍需 Phase 2 验证。
- [ ] Milvus 故障、projection pending、stale、partial 和 coverage gap 不能转为 event absent。
- [ ] `pytest tests/retrieval tests/indexing -q` 与离线 recall/Scope/重放报告通过。

Phase 2 只能消费 `base_index_revision=active` 且 manifest/generation ready 的结果；Phase 5 才能通过灰度 flag 发布新 generation。SQLite/LEANN 仅用于本地开发、单元测试或离线实验，绝不作为生产 fallback。

## 主计划章节对应

| 本实施计划 | 主计划章节 |
|---|---|
| EmbeddingRecord、向量映射和存储权威 | §3.7、§7.3、§7.15、§13 |
| Milvus schema、过滤和 generation | §6.4、§9.6、§10.1、§11 |
| Query+Seed 双路召回和动态候选 | §5.4、§5.4.1、§6.4、§9.6 |
| manifest/CAS/reconciliation | §7.3、§7.5、§7.14、§11、§12.2 |
| 阶段边界 | §8.0 Phase 3、§13 默认决策 |

本文件只规划 Phase 3D 的实现，不修改业务源码，也不改变主计划中 Phase 2、Phase 3A–3C、Phase 4A–4B 或 Phase 5 的职责边界。
