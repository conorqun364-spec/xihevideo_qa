# 道路检测微调迁移至新服务器 — 2026-11-22

用户已授权恢复任务并使用新服务器 `connect.nmb1.seetacloud.com:12252`。凭据不写入文件。

## 克隆状态和恢复方式

- 新服务器为 RTX 4090，24,564 MiB 显存，驱动 595.71.05；容器 CPU 配额为 16 核。
- 克隆环境：Torch 2.5.1+cu124、Ultralytics 8.4.0。
- 原微调目录：`/root/autodl-tmp/xihe-road/runs/yolo26s-road-v2-person-focus-r2`。
- `results.csv` 已保存 1 轮；`last.pt` 的 epoch=0、优化器状态存在，warmup_bias_lr=0，AMP=False。原进程未在新服务器运行。
- 恢复前已复制 best.pt、last.pt、CSV、args.yaml、run.json 到 `experiments/accuracy-v2-20261122/migration-12252/checkpoint-before-resume`。
- 采用 Ultralytics 原生 resume 恢复优化器、EMA、学习率进度，从第 2 轮继续至原定最多 12 轮；调整 batch/workers，不重做已完成的第 1 轮。

## 显存与速度实测

使用真实强化训练数据、YOLO26s、640 输入、FP32，包含数据增强和反向更新。每种配置预热 8 批，计时 16 批。以下不包含数据准备及验证时间，也不代表推理速度。

| batch | workers | 训练图片/秒 | 峰值预留显存 GiB |
| --- | --- | --- | --- |
| 8 | 4 | 96.53 | 4.66 |
| 16 | 4 | 131.49 | 9.00 |
| 32 | 4 | 143.51 | 17.48 |
| 32 | 8 | 141.64 | 17.48 |

选用 batch=32、workers=4，短程实测吞吐较 batch=8 提高约 48.7%。累计有效批量维持 64，AMP 保持关闭。仍需以完整轮次用时确认实际加速；批量变化使数据顺序和批归一化统计不同，不声称逐位复现旧训练。

## 可见日志

Windows Terminal 中已启动 `Xihe - Live Training 12252` 标签页。可重新执行本地脚本：

`E:/code/my/_code/xihevideo_causal_qa/data/road-detector-verification/remote-session/view-training-12252.ps1`

日志密钥仅允许查看本次固定日志、禁止转发，脚本设置 7 天有效期。服务器 OpenSSH 不接受最初的 expiry-time 时间格式，改用强制查看脚本内的到期检查，保持受限授权范围。

远端统一日志：`/root/autodl-tmp/xihe-road/experiments/accuracy-v2-20261122/migration-12252/activity.log`。

## 实验输出

- `benchmark.json`：实测与配置选择。
- `state.json`：最新阶段，开始训练前校验克隆数据。
- `resume-verification.json`：实际恢复参数、起始轮次和有效批量断言。
- `candidate-val-640/`：固定验证集候选评估。
- `validation-comparison.json`：行人收益与车辆保持门槛。
- 通过验证门槛才执行 `baseline-test-640/`、`candidate-test-640/` 和 `test-comparison.json`。

恢复管线启动时 PID 为 2259；后续应按命令行核实，不能假设 PID 持续有效。

## 完成结果

2026-11-22 13:21:36（UTC+8）完成 12 轮训练；11 轮续训累计 850.52 秒，平均 77.32 秒/轮。实际恢复参数与优化器、EMA、有效批量断言通过。CSV 最佳轮为第 9 轮。

原 0.25 阈值在验证集上未通过行人精确率门槛。随后仅用验证集选择行人 0.35、车辆 0.25，并于 13:26:37 冻结配置，再运行测试集。原始失败结果和阈值选择证据均保留。

测试集行人 AP50 为 71.11% → 71.92%，AP50–95 为 38.98% → 41.22%；最终配置的召回率为 69.92% → 70.34%，精确率为 72.37% → 68.60%。漏检 71 → 70，误检 63 → 76，实际收益有限，v2 作为候选保存。

本地目录：`E:/code/my/_code/xihevideo_causal_qa/data/road/trained/yolo26s-road-v2-person-focus`。压缩包及 91 个源文件哈希通过；best/last 本机 CPU 推理通过；完整优化器/EMA 检查点已保存。

完整数据、阈值说明、测试对照、推理命令和校验记录见 `reports/road-accuracy-v2-results-20261122.md`。
