# 道路车辆/行人训练代码交付与验证

日期：2026-11-19。范围：数据查找、数据准备和训练/评估/导出代码。没有租服务器、下载完整图片包或启动训练，没有将随机测试权重接入应用。

## 实现

- `src/xihevideo_causal_qa/road_training/`：官方来源目录，MIO-TCD CSV 解析和 YOLO 转换，分组/像素重复保护，可复现抽样，完整校验，训练参数与运行记录，共用 AP101 评估、COCO 基线映射、结果对比和 ONNX 导出。
- `scripts/road-detector.py`：7 个子命令 `sources / prepare-mio / validate / train / evaluate / compare / export`。
- `training/road-detector/`：中文操作说明、默认训练 TOML、独立训练依赖；README 增加入口。
- 只新增训练工作流与测试，没有修改已有模型工具/API实现。代码留在当前工作区，未提交或推送。

## 官方数据核对

已读取官方页面与官方代码包，修正为实际可用的 `.tar` 地址：

- 图片包：`https://tcd.miovision.com/static/dataset/MIO-TCD-Localization.tar`，HEAD 200，3,739,303,424 字节；**未下载图片包**。
- 标注/代码包：`https://tcd.miovision.com/static/dataset/MIO-TCD-Localization-Code.tar`，200，26,089,472 字节；已下载用于读取标注与验证格式。
- 代码包 SHA-256：`928e0a4ef3796fc6b150726f271ad0ea1460632f72ae29b94fe92c352559b3cd`。
- 新解析器成功读取完整 `gt_train.csv`：110,000 张图片，351,549 个目标，其中 pedestrian 7,128 个。
- 官方评估器使用 `x2-x1+1`、`y2-y1+1`，实现已按包含式坐标转换，保留单像素框。
- MIO 来源许可为 CC BY-NC-SA 4.0；原型数据的商用授权需另行确认。

解析产物在 `data/road-detector-verification/source/`（git 忽略）。由于未下载完整图片，尚未验证全部真实图片的解码和边界框与图像尺寸一致性；转换时会检查并报告错误。

## 自动化与独立审查

执行：

```powershell
.venv/Scripts/python.exe -m pytest tests/road_training tests/model_tools -q --junitxml=reports/road-detector-20261119.xml
```

结果：**163 passed，30.60 秒**，包括新增 38 项测试和已有模型工具 125 项回归。存在两个已有依赖弃用警告：Starlette/httpx 与 Python `audioop`。测试报告为同目录 XML。

新增测试先失败后实现；独立只读审查另外发现两个问题，新增回归先观察到 4 failed / 34 passed，再修复并纳入最终 163 项测试：

1. 图像 letterbox 裁剪可能产生零面积预测框，评分器现在将其保留为 IoU=0 的假阳性，不终止整次评估。
2. 训练、评估、导出显式要求 `task=detect`，防止同名类别的分类/分割权重被误当作检测模型。

`road-detector.py --help` 与 `sources` 正常；`git diff --check` 通过（既有文件有 CRLF 提示，无空白错误）。

## 真实运行库验证（未训练）

使用隔离安装在 `data/road-detector-verification/runtime/` 的 Ultralytics 8.4.0、ONNX 1.17.0 和 ONNX Runtime 1.20.1，复用本机 Python 3.11.14 / Torch 2.5.1 CPU。没有把新依赖安装进应用环境。

执行：

```powershell
.venv/Scripts/python.exe -u scripts/verify-road-detector-runtime.py --runtime-path data/road-detector-verification/runtime --output data/road-detector-verification/smoke-v2
```

通过以下实际步骤：

- 生成 30 张可复现合成图片并转换、校验数据集。
- Ultralytics 原生 `check_det_dataset` 成功读取生成的可搬迁 `dataset.yaml` 和图片列表。
- 根据 YOLO26n 架构创建随机的两类检测权重，训练命令 dry-run 没有创建训练目录。
- 对 test 的 3 张图片执行真实 CPU 推理，评分与证据文件保存成功。
- 实际导出两类 ONNX，并通过 `onnx.checker.check_model`。
- ONNX Runtime CPU 实际加载执行，64×64 输入的输出张量形状为 `[1, 84, 6]`。

结果文件：`data/road-detector-verification/smoke-v2/verification.json`，明确记录 `trained=false`、`accuracy_verified=false`。ONNX 导出包含 Torch 的 advanced-indexing 通用警告；本次图结构校验与实际运行通过，未做 PyTorch/ONNX 全量数值等价验证。

首次检查遇到本机 Python 读取已有依赖模块耗时很长，已终止那次检查与回归进程并用诊断导入定位；重新执行后完成。测试时 Ultralytics 原生数据检查自动获取了约 755 KB 的绘图字体；未下载预训练权重。

## 尚待真实数据/算力的工作

- 完整图片下载、人工抽查标注、分组信息获取，以及目标摄像头的夜间/小目标样本准备。
- 在租赁 GPU 上试训与正式微调，比较原始 COCO 模型与新模型的两类指标。
- 道路录像实际精度和完整视频吞吐验收。
- 将验收通过的 bundle 接入 `detect_objects` 的真实推理 provider；本次没有切换现有问答行为。

没有分组时 `--allow-image-split` 只支持原型划分；完全重复像素受保护，近重复/同场景泄漏仍不能排除。报告不会将这类分数解释为跨摄像头泛化能力。
