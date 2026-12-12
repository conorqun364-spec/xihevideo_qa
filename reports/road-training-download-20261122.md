# 道路检测模型本地备份与验证 — 2026-11-22

## 保存位置

- 本地目录：`E:/code/my/_code/xihevideo_causal_qa/data/road/trained/yolo26s-road-v1`
- 最佳权重：`weights/best.pt`，20,297,470 字节，用于后续推理。
- 最后一轮权重：`weights/last.pt`，20,297,470 字节。
- 原始备份包：`E:/code/my/_code/xihevideo_causal_qa/data/road/trained/yolo26s-road-v1-20261122-020243.tar.gz`，46,102,821 字节。
- 来源：用户授权服务器 `connect.nmb1.seetacloud.com:12133` 的 `/root/autodl-tmp/xihe-road/runs/yolo26s-road-v1`。
- 服务器上的原始训练结果保留；本次未关闭服务器，也未接入应用服务。密码未写入备份或报告。

## 训练结果

服务器 `pipeline-state.json` 和 `run.json` 均为 `completed`。训练在 2026-11-22 01:53:48（UTC+8）完成，日志显示 80 轮耗时 7.121 小时。`results.csv` 共 80 行，所有数值均为有限值。

模型为 YOLO26s，类别固定为 `0: person`、`1: vehicle`。最佳权重内保存的指标与 CSV 第 78 轮一致：验证集 Precision 0.78520、Recall 0.77321、mAP50 0.81820、mAP50–95 0.56025。最后一轮 mAP50 为 0.81705、mAP50–95 为 0.55973。这些是训练阶段的验证集指标，不是独立测试集的重新评测。

最终最佳权重验证日志中的分类别 mAP50 为：行人约 0.664、车辆约 0.973。数据采用 image_only 划分，不能据此判断跨摄像头泛化。

## 备份内容

备份包包含 45 个文件：44 个源文件以及 `BACKUP-MANIFEST.json` 文件清单。

- 正式训练的 best/last 权重、参数、run.json、results.csv、数据配置及 train/val/test 图片路径清单。
- 完整训练日志、最终状态、GPU 和依赖环境记录、初始权重来源记录。
- 数据集摘要、36,000 条图片清单、原始下载记录。
- 服务器实际使用的训练入口、数据准备模块及启动脚本。
- 4 张测试集图片与对应标签，供本地推理验证。

未下载完整图片数据集、原始数据压缩包、Python 虚拟环境。备份中的原始配置保留服务器路径；如需重新训练，需要准备数据并调整本地路径。原始 run 和配置未被改写。

## 文件完整性

下载通过 SSH/SCP，使用已有服务器主机密钥校验。先比对压缩包 SHA-256，再解压并逐一比对 44 个源文件的大小和 SHA-256，全部一致。完整结果见模型目录内 `verification/integrity.json`。

| 文件 | SHA-256 |
| --- | --- |
| 备份包 | `d6317f30eb47d740708bed770c4e49afa74c809e681541e9fd4e0497d186486b` |
| best.pt | `60a72297c96d062560f99e61c5261450bcb8ce0f710a263214253a0e1d5eee10` |
| last.pt | `7b13b701517d06db1617ab6d4a0291451e15cbb80a73156cde407b957e237ccd` |

## 本地执行验证

使用现有独立环境 `training/road-detector/.venv/Scripts/python.exe`：Python 3.11.14、Torch 2.5.1+cpu、Ultralytics 8.4.0。两份权重均成功加载，检测任务和类别正确，所有模型参数为有限值。

在 CPU 上以 imgsz=640、conf=0.25 实际运行：best.pt 检测 4 张图片，last.pt 检测 1 张图片，全部执行成功，输出坐标和置信度均为有限值。详细结果在 `verification/local-inference.json`；4 张带检测框图片位于 `verification/prediction-*.jpg`。

| best.pt 测试样例 | 标注数量 | 预测数量 |
| --- | --- | --- |
| 00000016.jpg | 车辆 6 | 车辆 6 |
| 00000078.jpg | 车辆 1 | 车辆 1 |
| 00000561.jpg | 行人 2、车辆 13 | 行人 2、车辆 13 |
| 00001204.jpg | 行人 1、车辆 4 | 车辆 5、行人 0 |

数量相同不代表定位准确；最后一张出现行人漏检且预测车辆数多于标注。此次检查用于确认备份完整、模型能在本地执行，不构成完整精度评估。

训练结束时服务器已移除权重中的优化器状态；两份权重可用于推理和作为再次训练的初始化，但不能视为包含完整优化器状态的无缝续训检查点。

## 本地调用示例

在项目根目录 PowerShell 中执行：

```powershell
& './training/road-detector/.venv/Scripts/python.exe' -c "from ultralytics import YOLO; m=YOLO('E:/code/my/_code/xihevideo_causal_qa/data/road/trained/yolo26s-road-v1/weights/best.pt'); print(m.names); r=m.predict('E:/code/my/_code/xihevideo_causal_qa/data/road/trained/yolo26s-road-v1/samples/images/00000561.jpg', device='cpu', imgsz=640, conf=0.25); print(r[0].summary())"
```

`data/` 为 Git 忽略目录，因此模型与备份包保存在本机磁盘，不会随普通 Git 提交上传。
