# 道路监控行人和车辆检测模型 v3 训练说明

本说明对应 2026 年 11 月 22 日完成的 `yolo26s-road-v3-clean-small`。模型以 YOLO26s 为基础，在 v2 权重上微调，输出每张图片中行人和车辆的位置及置信度。本轮优先减少远处行人的漏检，同时控制误检和推理耗时。

在 3,600 张道路监控图片上，v3 比 v2 **少漏检 2 个行人实例、少误检 11 次**，行人 AP50 从 **71.92%** 升至 **73.29%**，车辆 AP50 约为 **96.26%**。验证集的行人召回率提升低于预设目标，v3 当前作为候选模型保存。

## YOLO26s 的训练方法

### 模型从什么权重开始

这套道路检测器采用**有监督的迁移学习**。第一版 v1 用 Ultralytics 的预训练权重 `yolo26s.pt` 初始化，按道路数据的标注训练 `person` 和 `vehicle` 两类。v2 载入 v1 的 `best.pt` 继续微调，v3 再载入 v2 的 `best.pt`，在清洗和补充后的数据上训练 12 轮。本轮沿用 YOLO26s 的模型结构，训练配置使用 `resume=False` 和 `freeze=None`，即从 v2 载入模型权重，重新建立优化器，允许网络中的可训练参数一起更新。[v1 训练参数](E:/code/my/_code/xihevideo_causal_qa/data/road/trained/yolo26s-road-v1/args.yaml) · [v2 训练记录](E:/code/my/_code/xihevideo_causal_qa/data/road/trained/yolo26s-road-v2-person-focus/run.json) · [v3 训练参数](E:/code/my/_code/xihevideo_causal_qa/data/road/trained/yolo26s-road-v3-clean-small/args.yaml)

### 图片和标注怎么进入模型

每张训练图对应一个同名的 YOLO `.txt` 标签文件。每行标注写成 `类别编号 中心点x 中心点y 宽 高`，坐标和尺寸按原图宽高归一化到 0 至 1。类别编号固定为 `0=person`、`1=vehicle`。例如示例标签 `0 0.50 0.60 0.08 0.25` 表示一个行人，框中心在图片宽度的 50%、高度的 60% 处，框宽和框高分别占原图的 8% 和 25%。项目的 `dataset.yaml` 通过图片清单指定训练、验证和测试划分，Ultralytics 根据图片路径找到对应标签。[YOLO 检测数据格式](https://docs.ultralytics.com/datasets/detect/) · [本次数据配置](E:/code/my/_code/xihevideo_causal_qa/data/road/trained/yolo26s-road-v3-clean-small/experiment/dataset.yaml)

### 每一批图片怎样更新权重

1. **预处理和前向计算。** 训练器按配置对图片和标注框同步做数据增强，将图片整理到 640 的输入尺寸。YOLO26s 用多尺度特征同时预测候选框的位置和类别分数。
2. **将预测与人工标注匹配。** 本轮的 YOLO26s 启用了端到端模式。训练器在一对多分支中给一个标注目标分配多个候选位置，在一对一分支中学习为一个目标选出单个匹配候选。两套分支的损失共同参与训练，Ultralytics 随训练推进逐步提高一对一分支的损失权重。[YOLO26 模型说明](https://docs.ultralytics.com/models/yolo26/) · [本地 Ultralytics 端到端损失](E:/code/my/_code/xihevideo_causal_qa/training/road-detector/.venv/Lib/site-packages/ultralytics/utils/loss.py:1126)
3. **算损失并反向传播。** 分类损失衡量行人和车辆的类别分数与匹配目标的差异。定位损失用 CIoU 和坐标距离的 L1 误差衡量预测框与标注框的差异。PyTorch 反向传播计算梯度，AdamW 用梯度更新权重。每轮结束后，用验证集计算检测指标并记录检查点。训练日志用于跟踪收敛，最终效果以本文后面的验证和测试指标衡量。[训练曲线原始数据](E:/code/my/_code/xihevideo_causal_qa/data/road/trained/yolo26s-road-v3-clean-small/results.csv)

### 项目实际怎么调用训练器

原训练脚本用 Ultralytics 8.4.0 加载 v2 权重，再调用 `model.train(...)`。下面摘录本次训练的关键参数，两个路径对应原服务器工作目录中的输入。

```python
from ultralytics import YOLO

model = YOLO("runs/yolo26s-road-v2-person-focus-r2/weights/best.pt")
model.train(
    data="experiments/accuracy-v3-20261122/dataset.yaml",
    epochs=12,
    imgsz=640,
    device="0",
    batch=32,
    nbs=64,
    optimizer="AdamW",
    lr0=0.0001,
    lrf=0.1,
    cos_lr=True,
    warmup_epochs=1.0,
    warmup_bias_lr=0.0,
    mosaic=0.25,
    close_mosaic=4,
    amp=False,
    save_period=1,
)
```

完整流程由下面的命令启动。脚本先比较批量 16 和 32 的速度及显存，再用 384 张训练图试训一轮并检查验证指标，最后以选出的批量开始正式训练。脚本使用原服务器上的数据、权重和实验目录，换环境复现时需同步调整路径。完整代码还包含逐类别指标记录和 `person-best.pt` 保存逻辑。[训练脚本](E:/code/my/_code/xihevideo_causal_qa/data/road/trained/yolo26s-road-v3-clean-small/implementation/train-accuracy-v3.py)

```bash
cd /root/autodl-tmp/xihe-road
.venv/bin/python -u experiments/accuracy-v3-20261122/implementation/train-accuracy-v3.py pipeline
```

## 用了什么数据

| 数据来源 | 场景 | 在本次训练和评测中的用途 |
| --- | --- | --- |
| MIO-TCD Localization | 固定道路摄像头拍摄的交通场景 | 提供主要训练样本和道路背景。项目原有的验证集和回归测试集各 3,600 张，分别用于选模和版本对比。 |
| VisDrone2019-DET | 无人机俯拍的交通场景，包含大量小目标 | 从过滤后的训练划分中选取 1,500 张含行人的图片，补充远处和小尺度目标。过滤后的 994 张 test-dev 图片用于外部评测。 |

两套数据统一为 `person` 和 `vehicle` 两类。MIO-TCD 的轿车、公交车、卡车等机动车合并为 `vehicle`。VisDrone 的 pedestrian 和 people 合并为 `person`，轿车、厢式车、卡车和公交车合并为 `vehicle`。对于带有忽略区域、忽略标注或类别 11 标注的 VisDrone 图片，预处理按整图剔除，避免把这些区域中的目标当成背景。

最终训练集共 **19,047 张图**，含 **26,547 个行人框**和 **92,228 个车辆框**。数据准备使用两套数据的训练划分，并检查了训练图与保留集之间的像素重复。原道路保留集的图片和标签通过了完整性校验。[数据统计](E:/code/my/_code/xihevideo_causal_qa/data/road/trained/yolo26s-road-v3-clean-small/provenance/mio-refinement-v3/summary.json)

## 针对道路场景做了哪些优化

1. **筛出疑似漏标的背景图。** 用 v2 扫描 26,597 张没有行人或骑行者标注的 MIO 训练图。有 646 张出现置信度至少为 0.05 的行人预测。抽查高分样本后，确认其中确有可见但未标注的人。将 646 张疑似样本统一排除，其中 148 张已经用于 v2 训练。这个数量是筛查结果，实际确认的漏标来自人工抽查和对原始标注的核对。
2. **同时补充行人和道路背景。** 从其余 MIO 训练图补入 8,000 张无行人标注的背景样本，保留图中原有的车辆标注。再加入 1,500 张带有人工标注的 VisDrone 训练图，补充小行人和不同视角的样本。v2 的预测只用于筛查疑似图片，训练标签沿用原有标注。[数据筛查与处理记录](E:/code/my/_code/xihevideo_causal_qa/reports/road-accuracy-v3-results-20261122.md)
3. **用较小学习率微调，训练后段关闭拼图增强。** 初始学习率设为 `0.0001`，让已有权重逐步适应新数据。Mosaic 将多张训练图拼接成一个样本，本轮使用概率为 `0.25`，最后 4 轮关闭这项增强。[实际训练配置](E:/code/my/_code/xihevideo_causal_qa/data/road/trained/yolo26s-road-v3-clean-small/run.json)
4. **按显存和实测吞吐选择批量。** 短测中，批量 16 为 130.04 张/秒，峰值预留显存约 9.00 GiB。批量 32 为 143.95 张/秒，约 17.54 GiB。正式训练每批处理 32 张图，名义批量设为 64，短测中通过梯度累积达到有效批量 64。12 轮训练日志累计用时约 29 分钟。[训练吞吐与显存记录](E:/code/my/_code/xihevideo_causal_qa/data/road/trained/yolo26s-road-v3-clean-small/experiment/benchmark.json)
5. **在验证集上选权重和置信度阈值。** 对比常规最优权重、行人最优权重和最后一轮权重，在控制行人误检数、精确率和车辆 AP 的约束下优先考虑行人召回。最终保存第 12 轮权重，行人阈值为 `0.405013`，车辆阈值为 `0.25`。权重和阈值冻结后，再跑道路回归和外部航拍评测。[选模记录](E:/code/my/_code/xihevideo_causal_qa/data/road/trained/yolo26s-road-v3-clean-small/experiment/selection.json)

## 训练出来的模型效果

### 道路监控回归集

这组评测包含 3,600 张图、236 个行人标注框和 11,273 个车辆标注框。v2 和 v3 使用各自交付的行人阈值，车辆阈值均为 0.25。精确率衡量报出的目标有多少匹配标注，召回率衡量标注目标有多少被检出。AP50 综合不同置信度阈值下的精确率与召回率，匹配时要求预测框与标注框的交并比至少为 0.50。

| 指标 | v2 | v3 |
| --- | ---: | ---: |
| 行人精确率 | 68.60% | **72.10%** |
| 行人召回率 | 70.34% | **71.19%** |
| 行人 AP50 | 71.92% | **73.29%** |
| 行人漏检数 | 70 | **68** |
| 行人误检数 | 76 | **65** |
| 车辆精确率 | 89.88% | 89.31% |
| 车辆召回率 | 94.13% | 94.56% |
| 车辆 AP50 | 96.25% | 96.26% |
| 单张处理时间 | 6.78 ms | 7.11 ms |

计时使用同一张 RTX 4090、640 输入和批量 8，涵盖热缓存图片解码、预处理、模型计算和后处理。在实际视频中，抽帧和解码等环节还会影响整体速度。[道路与航拍评测原始指标](E:/code/my/_code/xihevideo_causal_qa/data/road/trained/yolo26s-road-v3-clean-small/experiment/heldout-results.json)

### 外部航拍数据与剩余短板

在过滤后的 994 张 VisDrone test-dev 图片上，相比 v2，v3 的行人 AP50 从 **2.03%** 升至 **13.42%**，车辆 AP50 从 **6.82%** 升至 **61.43%**。按冻结的行人阈值运行，v3 只检出 **430 个行人实例**，共 9,607 个标注实例，召回率为 **4.48%**。其中按 640 输入缩放后，框面积不足 `16 × 16` 像素的行人有 8,962 个，仅检出 206 个。这组数字采用项目过滤后的航拍子集和类别定义。道路回归集按图片划分，原始行人标注也可能存在漏标，跨摄像头效果仍需实际录像验证。[完整评测报告](E:/code/my/_code/xihevideo_causal_qa/reports/road-accuracy-v3-results-20261122.md)

在用于选模的道路验证集上，行人召回率相比 v1 从 **57.69%** 升至 **60.26%**，按原始值计算提升 **2.56 个百分点**，低于预设的 **3 个百分点**门槛。在相同误检与精确率约束下，v3 比 v2 只多检出 1 个行人实例。当前的收益主要体现在道路场景的误检减少，以及航拍场景的检测指标改善。极小行人依然容易漏检。

## 模型文件

最终权重已保存到本地，并完成 CPU 加载和样例推理验证。复现本报告的运行效果时，使用 `selected.pt` 和它配套的推理配置。[模型权重](E:/code/my/_code/xihevideo_causal_qa/data/road/trained/yolo26s-road-v3-clean-small/weights/selected.pt) · [推理配置](E:/code/my/_code/xihevideo_causal_qa/data/road/trained/yolo26s-road-v3-clean-small/inference-profile.json) · [本地验证记录](E:/code/my/_code/xihevideo_causal_qa/data/road/trained/yolo26s-road-v3-clean-small/verification/local-inference.json)
