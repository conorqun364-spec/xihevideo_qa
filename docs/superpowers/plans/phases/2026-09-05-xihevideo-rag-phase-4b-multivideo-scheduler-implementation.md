# Phase 4B 多视频并发与资源调度实施计划

> **Standalone implementation override:** 本阶段在 `E:\code\my\_code\xihevideo_causal_qa` 内实施；旧 XiheVideo/XiHeRAG 仓库保持只读。
>
> **For agentic workers:** 本阶段实现跨视频和跨 shard 的资源调度，不改变单视频的智能切分、抽帧或 occurrence 聚合算法。先完成失败测试，再实现 scheduler/resource lease/checkpoint，最后运行故障注入和恢复验证。

**Goal:** 在企业级 Runtime 基础上实现受资源约束的多视频并发：租户公平、GPU/CPU/IO/provider 资源池、背压、幂等重试、checkpoint/resume、取消传播和 revision CAS 发布。

**Architecture:** `VideoBatchScheduler` 负责 batch→video→shard→stage→tool 的调度；`ProcessingShard` 只负责可恢复执行单元，不代表语义事件。调度器向 Phase 3A/3B/3C/3D 提供资源 lease 和 checkpoint，不把无界 `gather` 或单视频串行 worker 带入生产。

**Tech Stack:** Python async worker pool、PostgreSQL job/checkpoint 状态、Redis/队列（按现有部署选择）、GPU/CPU/IO semaphore、对象存储临时 artifact、pytest/故障注入。

## Global Constraints

**2026-10-07 implementation mapping:** `batch/scheduler.py::VideoBatchScheduler`
uses the durable `batch/repository.py`, `workers/video_worker.py` and existing
runtime ledger through `batch/runtime_hooks.py`. Batch workers own migration
`0008_scheduler.sql`. Recovery/publication tests and remaining deployment
limitations are recorded in `.superpowers/sdd/batch7-report.md` and `reports/`.

- 单视频失败不得阻塞其他视频；单 shard 失败不得使整批隐式成功。
- 所有资源必须有 lease、heartbeat、deadline、释放动作和 owner；租约过期由 supervisor 回收。
- 不允许无界任务提交或无界 `gather`；并发度按 tenant、video、shard、resource class 分层限制。
- retry 必须幂等，不能重复写 occurrence、EmbeddingRecord、artifact 或计费事件。
- 新 revision/新 index generation 通过 CAS 发布；部分完成只能保持 staging，不影响旧 active revision。
- 取消必须传播到子视频、shard、stage、tool，并在资源清理后结束。

## 前置依赖与非目标

**前置依赖：** Phase 3A、3B、Phase 4A；Phase 3C/3D 的 worker 接口必须声明幂等键。主计划 §3.5、§4.6、§7.5、§9.5。

**非目标：** 不改变媒体时间映射、运动峰值、抽帧算法、occurrence merge profile 或 causal ReAct；只提供执行和发布基础设施。

**Migration ownership:** Phase 4B 独占 `src\xihevideo_causal_qa\migrations\0008_scheduler.sql`，调度持久化集中在 `batch\repository.py`；不得修改 Phase 4A runtime migration/repository。

## 文件责任地图

| 责任 | Create | Modify | Test |
|---|---|---|---|
| Batch scheduler | `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\batch\scheduler.py`、`queue.py` | `src\xihevideo_causal_qa\workers\video_worker.py` | `tests\runtime\test_batch_scheduler.py` |
| Resource pools | `src\xihevideo_causal_qa\batch\resource_pool.py`、`lease.py` | `src\xihevideo_causal_qa\runtime\supervisor.py` | `tests\runtime\test_resource_leases.py` |
| Fairness/backpressure | `src\xihevideo_causal_qa\batch\fairness.py`、`backpressure.py` | 无 | `tests\runtime\test_tenant_fairness.py` |
| Checkpoint/resume | `src\xihevideo_causal_qa\batch\checkpoint.py`、`retry.py` | `src\xihevideo_causal_qa\batch\repository.py` | `tests\runtime\test_checkpoint_resume.py` |
| Artifact isolation/CAS | `src\xihevideo_causal_qa\batch\artifact_scope.py` | `revision_service.py`、`artifact_gc.py` | `tests\indexing\test_revision_cas_batch.py` |
| Cancellation integration | `src\xihevideo_causal_qa\batch\cancellation_bridge.py` | `src\xihevideo_causal_qa\runtime\cancellation.py` | `tests\runtime\test_batch_cancellation.py` |

## Interfaces

```text
submit_batch(request: BatchRequest) -> BatchRun
acquire_lease(resource: ResourceClass, request: LeaseRequest) -> ResourceLease
schedule_next(now) -> list[WorkItem]
checkpoint_stage(work_item, state, artifacts) -> Checkpoint
resume_batch(batch_id) -> BatchRun
retry_work(work_item, reason) -> RetryDecision
publish_revision_cas(revision_id, expected_active) -> PublishResult
```

`WorkItem` 必须携带 `tenant_id/video_id/revision_id/policy_snapshot_id/shard_id/stage/idempotency_key/priority/deadline`；`ResourceLease` 携带 owner、capacity、expires_at、heartbeat、release_reason；`Checkpoint` 携带 input digest、stage version、artifact refs、coverage、attempt id 和 next state。

## 实施任务

### Task 4B.1：定义 batch/video/shard/stage 状态和幂等键

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\batch\contracts.py`
- Modify: `src\xihevideo_causal_qa\runtime\errors.py`、`src\xihevideo_causal_qa\batch\repository.py`
- Test: `tests\runtime\test_batch_contracts.py`

**Interfaces:**

```text
make_work_item(batch, video, shard, stage) -> WorkItem
idempotency_key_for(item) -> str
validate_work_scope(item) -> None
```

- [ ] Step 1: 测试 batch/video/shard/stage 的状态转移和 scope mismatch。
- [ ] Step 2: 实现幂等键由 revision、policy hash、stage version、shard 和 input digest 组成，禁止使用随机 key 覆盖重试。
- [ ] Step 3: 测试同一 key 重放返回已有 terminal outcome，不重复写 canonical artifact。
- [ ] Step 4: 运行 `pytest tests/runtime/test_batch_contracts.py -q`。
- [ ] Step 5: 固化数据库唯一约束和状态版本。

失败/降级/回滚：状态冲突进入 retryable 或 manual_reconcile；不把同 key 的不同输入当作同一工作。

### Task 4B.2：实现资源池、lease 和 heartbeat

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\batch\resource_pool.py`、`lease.py`
- Modify: `src\xihevideo_causal_qa\runtime\supervisor.py`
- Test: `tests\runtime\test_resource_leases.py`

**Interfaces:**

```text
acquire_lease(resource, request) -> ResourceLease | None
heartbeat_lease(lease_id) -> LeaseState
release_lease(lease_id, reason) -> None
reclaim_expired_leases(now) -> list[Lease]
```

- [ ] Step 1: 写 GPU、CPU、IO、FFmpeg、ASR/VLM provider 各资源类的容量和超时测试。
- [ ] Step 2: 实现原子 acquire/release、owner 校验、heartbeat 和过期回收。
- [ ] Step 3: 测试 lease 泄漏、worker 崩溃、重复 release、deadline 和取消时释放。
- [ ] Step 4: 将 lease id 写入 Phase 4A ledger 和 trace。
- [ ] Step 5: 运行资源压力和 OOM 模拟，确认不超过硬上限。

失败/降级/回滚：无法获得 lease 时进入 queued/backpressure，不创建无 lease provider 调用；lease 不可确认时保护性锁定并由 supervisor 处理。

### Task 4B.3：实现租户公平、优先级和背压

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\batch\fairness.py`、`backpressure.py`
- Create: `src\xihevideo_causal_qa\batch\queue.py`
- Test: `tests\runtime\test_tenant_fairness.py`、`test_backpressure.py`

**Interfaces:**

```text
choose_next(queue_state, capacities) -> WorkItem | None
apply_backpressure(metrics, limits) -> QueueDecision
```

- [ ] Step 1: 写多租户 weighted fair、单租户 burst、deadline、低优先级暂停和饥饿检测测试。
- [ ] Step 2: 实现 tenant→video→shard 层级配额和每资源 class 的 admission control。
- [ ] Step 3: 测试队列满、GPU 无空闲、磁盘水位高、provider rate limit 时的背压和恢复。
- [ ] Step 4: 验证单视频失败不阻塞其他租户，且同一 video 不超 `max_segment_concurrency`。
- [ ] Step 5: 记录 queue wait、lease wait、fairness、drop/defer reason。

失败/降级/回滚：达到水位后暂停低优先级 ingestion 或延迟新 work item，不杀正在运行的安全任务；deadline 到期返回结构化 `deadline_exceeded`。

### Task 4B.4：实现 checkpoint/resume 和幂等 retry

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\batch\checkpoint.py`、`retry.py`
- Modify: `src\xihevideo_causal_qa\batch\repository.py`、`src\xihevideo_causal_qa\runtime\cancellation.py`
- Test: `tests\runtime\test_checkpoint_resume.py`

**Interfaces:**

```text
checkpoint_stage(item, state, artifacts) -> Checkpoint
resume_stage(checkpoint, current_scope) -> WorkItem
retry_work(item, failure) -> RetryDecision
```

- [ ] Step 1: 测试在 scan、segment、frame、provider、index projection 每个 stage 中断后恢复。
- [ ] Step 2: 实现 checkpoint digest、artifact refs、coverage、attempt、stage version 和 next state。
- [ ] Step 3: 测试进程崩溃、网络超时、provider rate limit、partial artifact、schema mismatch 和不可重试错误。
- [ ] Step 4: 验证 resume 不重复写 ActionObservation/EventOccurrence/EmbeddingRecord，也不重复计费。
- [ ] Step 5: 将 retry budget 与 Phase 4A deadline/cancellation 合并而不重置原始预算。

失败/降级/回滚：checkpoint 损坏或 scope stale 时从上一个安全 checkpoint 重建；没有安全 checkpoint 则只标 failed，不删除旧 active revision。

### Task 4B.5：实现 artifact 隔离、revision CAS 和垃圾回收

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\batch\artifact_scope.py`
- Modify: `src\xihevideo_causal_qa\services\revision_service.py`、`artifact_gc.py`
- Test: `tests\indexing\test_revision_cas_batch.py`

**Interfaces:**

```text
artifact_scope_for(item) -> ArtifactScope
publish_revision_cas(revision_id, expected_active) -> PublishResult
reconcile_orphans(revision_id) -> ReconcileReport
```

- [ ] Step 1: 测试两个 revision、两个 tenant、重复 shard 不能写同一 artifact key。
- [ ] Step 2: 实现目录/key 由 tenant/video/revision/policy/stage/attempt 组成，旧 revision 只读。
- [ ] Step 3: 实现所有 required stages 成功后的 CAS publish；任一 partial/invalid 保持 staging。
- [ ] Step 4: 测试 CAS 冲突、generation 不一致、孤儿 artifact、孤儿 Milvus row 和引用计数。
- [ ] Step 5: 运行 GC dry-run，再在门禁批准后执行有引用保护的清理。

失败/降级/回滚：CAS 失败不覆盖 active pointer；孤儿清理只删除无引用的派生物，不删除 canonical lineage、历史答案依赖或 active generation。

### Task 4B.6：整合 scheduler、worker 和取消传播

**Files:**

- Create: `E:\code\my\_code\xihevideo_causal_qa\src\xihevideo_causal_qa\batch\scheduler.py`、`cancellation_bridge.py`
- Modify: `src\xihevideo_causal_qa\workers\video_worker.py`
- Test: `tests\runtime\test_batch_scheduler.py`、`test_batch_cancellation.py`

**Interfaces:**

```text
submit_batch(request) -> BatchRun
schedule_next(now) -> list[WorkItem]
cancel_batch(batch_id, reason) -> CancellationState
```

- [ ] Step 1: 写 batch→video→shard→stage→tool 的执行 DAG 和取消传播测试。
- [ ] Step 2: 实现 bounded worker pool、lease acquisition、checkpoint、retry、progress 和 ledger hooks。
- [ ] Step 3: 测试一个视频失败时其他视频继续、单 shard 重试、取消后资源释放和 supervisor 恢复。
- [ ] Step 4: 运行长视频、多视频、混合 GPU/CPU provider 和磁盘压力场景。
- [ ] Step 5: 生成处理成功率、队列等待、资源利用、恢复次数和 CAS 冲突报告。

失败/降级/回滚：scheduler 自身故障时新 batch 停留 queued，已发布 revision 继续服务；不得部分宣布 batch 完成。

## 阶段退出门禁

- [ ] 无界 `gather`、无 lease provider 调用和无界队列均被测试阻止。
- [ ] 租户公平、资源硬上限、backpressure、heartbeat、取消释放和 supervisor reclaim 通过。
- [ ] checkpoint/resume 和 retry 幂等，不重复 occurrence、向量、artifact 或计费。
- [ ] CAS 发布只在 required stages 全部 ready 后切换 active；失败保留旧 revision。
- [ ] 单视频/单 shard 失败隔离，多视频长视频压力测试通过。
- [ ] Phase 4A ledger、trace、metrics 和故障报告可审计。

## 主计划对应关系

对应主计划 §3.5、§3.6 的并发边界、§4.6、§7.5、§7.16、§8.0 Phase 4、§9.5、§10.1–§10.3、§11、§12.2。
