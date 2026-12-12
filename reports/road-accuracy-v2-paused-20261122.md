# 行人检测优化任务暂停记录 — 2026-11-22

用户明确要求先暂停任务，后续继续。已停止本轮工作，不再发起训练、评估或修改。

## 远端暂停状态未确认

向已有 SSH 会话发送暂停命令时，连接已被远端关闭。随后通过相同 SSH 地址重连，返回 `banner exchange: Connection to UNKNOWN port -1: Connection refused`。没有收到 SIGSTOP 成功执行或进程状态回读，因此不能确认远端训练已暂停，也不能确认服务器已关机。

后续恢复时必须先检查实例状态和进程，不能直接重启训练或使用旧 PID。若进程仍在运行，读取其现状；若实例重启，检查磁盘检查点后决定恢复方式。

## 已完成工作

- 原模型已做固定验证集 640/960 对照，评估协议为 road-ap101-v1，阈值 0.25。
- 640：行人 precision 0.741758、recall 0.576923、AP50 0.664884、AP50–95 0.355309；车辆 AP50 0.967402；平均评测处理时间 6.996 ms/图。
- 960：行人 recall 0.602564、AP50 0.667975；平均评测处理时间 13.242 ms/图。因此本轮保持 640。
- 新训练集 9,695 张：3,493 张含行人，行人目标 6,632、车辆目标 37,572。补入 2,550 张原先未使用的行人图片，排除 18 张与留出集解码像素相同的图片。
- 原 val/test 各 3,600 张记录、图片哈希、标签哈希保持一致；跨集合 ID 和像素交集为 0。
- 新增 person_focus 数据准备模块、CLI 和独立训练 person-focus 预设；本地 60 项道路训练测试通过，独立审查无剩余重要问题。
- 修正试训中 AdamW 遗留 warmup_bias_lr=0.1 导致的退化；固定为 0 后试训对照通过。

## 最后确认的训练进度

最后成功回读时间为 2026-11-22 02:28:50（UTC+8）。正式微调已完成第 1 轮，共最多 12 轮；第 1 轮原生验证 mAP50=0.82557、mAP50–95=0.55685。这是训练阶段的原生指标，不能与上方项目评估协议直接比较；尚未完成正式新旧模型对照，不能宣称最终精度提升。

服务器工作目录：`/root/autodl-tmp/xihe-road`。

- 实验目录：`experiments/accuracy-v2-20261122`
- 正在使用的实现快照：`experiments/accuracy-v2-20261122/implementation-fixed`
- 管线脚本：`experiments/accuracy-v2-20261122/run-improvement-fixed.py`
- 运行状态：`experiments/accuracy-v2-20261122/improvement-state.json`
- 训练日志：`experiments/accuracy-v2-20261122/improvement-fixed.log`
- 正式运行目录：`runs/yolo26s-road-v2-person-focus-r2`
- 数据目录：`data/mio-person-focus-v2`
- 最后记录的管线 PID：2995（可能已失效，须核实命令行和进程组）。

原始失败试训目录 `runs/person-focus-preset-smoke` 和中止目录 `runs/yolo26s-road-v2-person-focus` 不可作为新模型使用。修正后的试训目录为 `runs/person-focus-preset-smoke-r2`。

## 后续续办顺序

1. 确认用户恢复任务授权，检查服务器是否可达；先读状态、日志、PID 和 results.csv。
2. 若原管线仍活着且处于 stopped 状态，核实 PID/PGID 后恢复进程；若已完成，直接检查结果；若进程消失，检查 last.pt 的 epoch、optimizer 和 train_args 后恢复，保留已有输出。
3. 固定验证集比较 v1/v2 的行人召回和 AP、车辆退化幅度。当前管线已设置验证门槛，失败时进入 review_required，不自动继续最终测试。
4. 候选通过后在原测试集做对照，记录实际速度；随后下载权重、日志和报告，逐项哈希核对并在本地推理。
5. 不把尚未完成的 v2 自动替换到应用中。

本地已有 v1 模型仍位于 `data/road/trained/yolo26s-road-v1`。新模型尚未下载回本地。
