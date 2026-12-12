# 道路车辆、行人检测：数据与训练代码

类别固定为 `0=person`、`1=vehicle`。车辆包含小汽车、客车、货车、皮卡和厢式车；不包含自行车、摩托车。默认微调 `yolo26s.pt`，也支持 `yolo26n.pt`。第一版正式模型已完成训练并保存到 `data/road/trained/yolo26s-road-v1`；网页问答中的模型工具不会因训练而自动切换。

## 行人强化微调（2026-11-22）

`prepare-person-focus` 从同一份原始 MIO 标注补入尚未参与第一轮的行人图片，保留原训练集所有含行人的图片、确定性抽取的车辆图片和所有目标负样本。每张图上的车辆标签仍然保留。原验证集和测试集的图片、标签、ID 和像素哈希原样保留；新增训练图片若与留出集解码像素相同则排除。它不能消除缺少摄像头分组时的近似场景重复。

下列命令以服务器项目根目录为工作目录，输出目录必须不存在，且须位于原数据目录之外：

```bash
.venv/bin/python scripts/road-detector.py prepare-person-focus \
  --base data/mio-v1 --images data/raw/train \
  --annotations data/road-detector-verification/source/gt_train.csv \
  --output data/mio-person-focus-v2 --vehicle-images 6000 --seed 42

.venv/bin/python training/road-detector/train.py \
  --data data/mio-person-focus-v2/dataset.yaml \
  --model runs/yolo26s-road-v1/weights/best.pt \
  --output runs/yolo26s-road-v2-person-focus \
  --preset person-focus --epochs 12 --patience 4 \
  --imgsz 640 --batch 8 --workers 4 --device 0
```

`--preset person-focus` 显式使用 AdamW、lr0=0.00015、lrf=0.1、余弦衰减、warmup=1、warmup_bias_lr=0、mosaic=0.25、最后至多4轮关闭 mosaic、scale=0.2、translate=0.05。输入尺寸和模型结构不变。普通入口不指定此选项时保持原默认参数。使用已训练权重和 AdamW 微调时必须控制偏置预热学习率；不能遗留框架的 0.1 默认值。

模型是否更好需要在相同留出数据、图像尺寸和预测阈值下对比，不能仅由训练损失下降判定。下面使用项目的 `road-ap101-v1` 协议，先评估验证集；测试集只用于最终选定后的比较。该协议与 Ultralytics 训练日志的 AP 实现存在差异，不应混用数值。

```bash
.venv/bin/python scripts/road-detector.py evaluate \
  --data data/mio-v1 --model runs/yolo26s-road-v2-person-focus/weights/best.pt \
  --output experiments/candidate-val-640 --label-space road --split val \
  --device 0 --imgsz 640 --batch 8 --confidence 0.25
```

新数据的 `focus.json` 记录选择参数、原始清单摘要和排除的重复图片；`summary.json` 记录实际类别数量。

## 独立训练文件与本机环境（2026-11-21）

训练入口已单独整理为本目录的 **`train.py`**。这个文件不导入主项目代码，可以和准备好的数据集一起复制到服务器运行。原来的 `scripts/road-detector.py` 继续提供数据准备、评估和导出。

本机没有检测到 NVIDIA GPU，独立环境配置为 CPU：`training/road-detector/.venv`。使用该环境的 Python，或直接使用 `train.cmd`，不用手动激活。以下命令在仓库根目录执行：

```powershell
# 检查当前训练环境，不启动训练
training/road-detector/train.cmd --check-env

# 查看独立训练文件参数
training/road-detector/train.cmd --help

# 数据准备完成后，检查数据与训练参数（不启动训练）
training/road-detector/train.cmd --data data/road/mio-v1/dataset.yaml --output data/road/runs/local-v1 --dry-run

# 明确启动训练时使用；CPU 正式训练较慢，建议租 GPU 后再跑全量
training/road-detector/train.cmd --data data/road/mio-v1/dataset.yaml --output data/road/runs/local-v1 --device cpu --batch 4
```

`--device auto` 是默认值：CUDA 可用时使用 GPU 0，否则使用 CPU。显式指定 GPU（如 `--device 0`）却不可用时会报错，不静默切到 CPU。默认 `workers=0` 适合本机 Windows；服务器可设置 `--workers 4`。单文件入口使用安全的固定默认 batch=4，并关闭 AMP，不做首次 AMP 校验的额外模型下载；它独立于原多功能入口的 `baseline.toml`，参数均由命令行给出。

本机环境可重新配置和检查：

```powershell
& training/road-detector/setup-env.ps1
```

安装脚本只操作同目录 `.venv`，使用 CPU Torch 2.5.1、torchvision 0.20.1 和 Ultralytics 8.4.0；`requirements-cpu.txt` 记录本机兼容版本。GPU 服务器请按后文选择 CUDA Torch，然后安装通用 `requirements.txt`，不要安装 CPU 专用文件。虚拟环境不可直接跨系统复制。

单文件要求数据遵循 YOLO 的 `images/`、`labels/` 布局，每张图片都要有同名标签文件，已确认无目标的图片用空标签。支持本项目生成的 JSON 格式 YAML 和标准 YAML；支持绝对路径和相对于数据文件/列表文件的路径。它检查文件、框、类别覆盖及图片路径跨集合重复；需要摄像头分组和像素重复校验时仍先使用 `prepare-mio` 和 `validate`。运行时保存解析后的数据列表、参数、数据摘要、实际环境版本和 `best.pt` 摘要，输出目录已存在时停止。

本机已实际通过依赖检查、52 项训练测试、CPU 推理、ONNX 导出与执行，以及 1 epoch 合成数据训练。训练固定 `single_cls=False`，避免本地权重遗留设置合并两类。验证记录见 `reports/road-training-environment-20261121.md`，所有依赖版本快照见同名 `.txt`。合成验证权重不用于真实道路识别。

## 1. 找到的数据与获取位置

核对日期：2026-11-19。

| 数据 | 官方入口 | 本版支持 |
| --- | --- | --- |
| MIO-TCD Localization | https://tcd.miovision.com/challenge/dataset.html | CSV 转 YOLO、校验、划分、训练与评估 |
| BDD100K | https://doc.bdd100k.com/download.html | 候选资料；尚未实现转换器 |
| VisDrone | https://github.com/VisDrone/VisDrone-Dataset | 候选资料；尚未实现转换器 |

**优先 MIO-TCD Localization。** 官方提供 137,743 张道路监控图片，其中 110,000 张为训练部分、27,743 张为盲测部分。只用带 `gt_train.csv` 标注的训练图片建立本项目的 train/val/test；不能把官方无标注 test 当作“没有车辆/行人”的负样本。

- 图片包（HEAD 返回 3,739,303,424 字节，约 3.74 GB）：https://tcd.miovision.com/static/dataset/MIO-TCD-Localization.tar
- 官方标注/评估代码包：https://tcd.miovision.com/static/dataset/MIO-TCD-Localization-Code.tar
- 官方代码包包含 `gt_train.csv`。已读取官方解析与评估源码，确认标注格式；大型图片包尚未下载。
- 已用本项目解析器读取完整官方 CSV：110,000 张图片、351,549 个目标，其中行人目标 7,128 个。行人明显少于车辆，试训后应单独检查其召回率，再考虑补充行人样本。
- MIO-TCD 官网限定非商业使用；用于商用项目之前需要确认相应授权。其他候选数据也应按官方许可获取。Ultralytics 软件许可与数据许可相互独立。

仅查看数据源，不下载：

```powershell
.venv/Scripts/python.exe scripts/road-detector.py sources
```

下载并解压后，将**实际包含训练 jpg 的目录**传给 `--images`，将代码包中的 `gt_train.csv` 传给 `--annotations`。不依赖压缩包顶层目录名称，避免不同镜像打包方式导致路径错误。准备数据时无需 GPU，无需安装 Ultralytics。

## 2. 本地数据准备

以下命令均在仓库根目录执行。将原始文件整理到：

```text
data/road/raw/train/00000000.jpg
data/road/raw/train/...
data/road/raw/gt_train.csv
```

先尝试 36,000 张的固定随机子集，默认约 80%/10%/10% 划分，实际图片数会受分组大小影响。数量是实验起点，不是精度保证。

```powershell
.venv/Scripts/python.exe scripts/road-detector.py prepare-mio --images data/road/raw/train --annotations data/road/raw/gt_train.csv --output data/road/mio-v1 --max-images 36000 --allow-image-split
.venv/Scripts/python.exe scripts/road-detector.py validate --data data/road/mio-v1
```

没有摄像头或视频分组信息时，需要明确指定 `--allow-image-split`。此时报告写入 `image_only` 和局限说明：仅能用于原型实验，不能证明跨摄像头泛化能力。**不要凭图片编号猜测摄像头编号。** 完全相同的解码像素会合并到同一划分，但近重复画面和同一场景仍可能跨划分。

如有真实摄像头/视频来源信息，提供 CSV：

```csv
image_id,group_id
00000000,camera_01
00000001,camera_01
00000002,camera_02
```

```powershell
.venv/Scripts/python.exe scripts/road-detector.py prepare-mio --images data/road/raw/train --annotations data/road/raw/gt_train.csv --groups data/road/raw/groups.csv --output data/road/mio-grouped-v1 --max-images 36000
```

分组必须覆盖选中的图片，并至少有三个独立组；同一组以及完全重复图片不会分到不同集合。每个集合必须包含两类目标，否则停止并要求扩大子集或调整分组。`--seed` 控制可复现抽样；`--ratios 0.8 0.1 0.1` 可调整比例；不传 `--max-images` 则使用全部已标注图片。

转换规则：

- 输入是无表头六列：`image_id,class,x1,y1,x2,y2`，一行一个目标，图片 ID 不含扩展名。
- 官方 MIO 的右下角端点是包含式坐标，宽高按 `x2-x1+1`、`y2-y1+1` 转为 YOLO 归一化中心和宽高；单像素框不会丢失。
- `pedestrian → person`；`car/bus/articulated_truck/pickup_truck/single_unit_truck/work_van/motorized_vehicle → vehicle`。官方将最后一种作为过小、无法细分的机动车，其评估兼容前面这些车型，因此在本版合并类中保留。
- `bicycle/motorcycle/non-motorized_vehicle` 不属于本版目标。已标注但仅含这些类别的图片保留为空标签负样本。CSV 没有记录的图片不会擅自作为负样本。
- 缺图、无法解码、未知类别、错误框、越界框会明确报错；不静默删除正样本。非正向 EXIF 图片拒绝处理，防止框和图方向不一致。
- 相同标注行去重并记录数量。现有输出目录不会被覆盖，失败不发布半成品数据目录。

输出：

```text
data/road/mio-v1/
  dataset.yaml                  # 相对路径，可把整个目录复制到训练服务器
  train.txt / val.txt / test.txt
  images/train|val|test/...
  labels/train|val|test/...
  manifest.jsonl                # 图片/标注/像素摘要、来源组、尺寸、类别和划分
  summary.json                  # 各集合图片数、目标数、负样本数和限制说明
```

`validate` 检查完整性、目标框、两类覆盖、列表与统计一致性、图片/标签摘要和重复图跨集合问题。不要手工修改生成的标签或列表后继续使用旧 manifest；应从修正后的源数据创建新数据版本。

## 3. 服务器训练环境

数据准备好以后再租 GPU。建议先试一张 24 GB 显存 GPU；实际 batch 和分辨率以短跑显存为准。使用独立环境，避免改变应用已有的 Torch/视频动作识别依赖。

Linux 示例（Python 3.11 或 3.12）：

```bash
python3 -m venv data/road-env
source data/road-env/bin/activate
python -m pip install --upgrade pip
# 先按服务器驱动和 PyTorch 官方安装页面选择匹配的 torch/torchvision CUDA 包。
python -m pip install -r training/road-detector/requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

PyTorch 官方安装选择器：https://pytorch.org/get-started/locally/

训练环境固定 `ultralytics==8.4.0`，支持 YOLO26。CUDA 与 Torch 的具体组合在确认租赁服务器后确定。训练报告记录实际 Python、Torch、Ultralytics 版本和权重 SHA-256。训练配置是 `baseline.toml`；错误键名会报错，避免拼错参数后悄悄使用默认值。

## 4. 干运行、试训、正式训练

先检查配置与完整数据，不加载模型、不下载权重、不启动训练：

```bash
python scripts/road-detector.py train --data data/road/mio-v1 --config training/road-detector/baseline.toml --output data/road/runs/smoke --dry-run
```

在已准备好的训练环境中，先跑 2 轮检查：

```bash
python scripts/road-detector.py train --data data/road/mio-v1 --config training/road-detector/baseline.toml --output data/road/runs/smoke --epochs 2 --batch 8
```

再正式训练：

```bash
python scripts/road-detector.py train --data data/road/mio-v1 --config training/road-detector/baseline.toml --output data/road/runs/yolo26s-v1
```

默认 640 输入、80 轮、自动 batch、GPU 0。可用 `--model yolo26n.pt` 比较更小模型，或 `--imgsz 960 --batch 4` 实验小目标分辨率；这些是实验参数，不能预先保证精度。CPU 验证可设 `--device cpu --batch 1`。

官方模型名会在真正执行时下载到 run 目录的 `pretrained/`；离线环境改用已有本地 `.pt` 权重。自定义权重路径必须存在，不能使用 `.yaml` 从零初始化冒充微调。完成后 `weights/best.pt` 是最佳权重，`run.json` 保存初始与最终权重摘要、数据版本、参数和运行状态；失败记录为 `failed`。训练/评估/导出均要求新输出目录。本版不提供自动断点续训。

## 5. 原始模型与微调模型公平比较

先在 `val` 上比较参数，最终验收时使用预留的 `test`。相同数据版本、集合、输入尺寸和评估参数才能比较。

```bash
python scripts/road-detector.py evaluate --data data/road/mio-v1 --model yolo26s.pt --label-space coco --split test --output data/road/eval/baseline
python scripts/road-detector.py evaluate --data data/road/mio-v1 --model data/road/runs/yolo26s-v1/weights/best.pt --label-space road --split test --output data/road/eval/finetuned
python scripts/road-detector.py compare --baseline data/road/eval/baseline/evaluation.json --candidate data/road/eval/finetuned/evaluation.json
```

预训练模型必须选 `coco`：按模型实际类别名将 `person→person`、`car/bus/truck→vehicle`，不把自行车/摩托车算入车辆。微调模型选 `road`，强制核对类别顺序。COCO 没有单独的皮卡/厢式车类别，这些场景上的覆盖差异本身是比较的一部分。

输出 `predictions.jsonl` 和 `evaluation.json`，包括：

- 两类各自的 Precision、Recall、TP/FP/FN（默认置信度 0.25，IoU 0.5）。
- AP50、AP50:95 及两类平均值。预测保留阈值默认 0.001，用于计算完整置信度排序。
- 图片数、数据版本、权重摘要、类别映射和实际软件版本。
- 预热后的批量图片推理耗时，包含图片解码、预处理和后处理；不等于完整视频处理速度。

基线和微调使用同一个 `road-ap101-v1` 评分器：每个 IoU 阈值按置信度排序做一对一匹配，使用 101 个召回点的插值 AP。**它不是官方 MIO challenge 指标，也不包含 COCO 的 crowd/area 分桶规则。** 不直接把 Ultralytics 训练日志里的 mAP 与本工具报告混比。`compare` 会拒绝不同数据、集合、协议或参数的报告。

公开图片测试不能替代真实道路录像验收。夜间、远距离、遮挡场景的漏检、误检和视频吞吐，还需要目标摄像头素材后分别检查。本版不宣称已具备生产精度。

## 6. 导出

```bash
python scripts/road-detector.py export --model data/road/runs/yolo26s-v1/weights/best.pt --output data/road/bundles/yolo26s-v1
```

生成 `model.pt`、`model.onnx`、`model.json`。ONNX 为 CPU 导出、固定 batch=1、固定输入尺寸、默认 opset=17；元数据记录两类名称、导出与权重摘要。不接受 COCO 80 类权重作为已微调两类模型导出。

这些是部署材料，尚未自动接入当前项目的 `detect_objects`。后续接入时需要读取源视频帧与真实时间戳、加载 bundle 并执行实际推理，再把目标框、置信度、模型版本和帧引用传给模型工具服务。检测器本身不负责跟踪、统计独立车辆数或判断事故，也不能解决起火时间问题。

## 7. 代码验证

```powershell
.venv/Scripts/python.exe -m pytest tests/road_training tests/model_tools -q
.venv/Scripts/python.exe scripts/road-detector.py --help
```

数据和指标测试不下载模型，使用合成图片及可手算目标框验证坐标、类别、数据泄漏和评估逻辑。训练适配层测试使用替代运行库，不代表执行过 GPU 训练。真实模型库的额外兼容检查和本次验证结果见 `reports/road-detector-20261119.md`。

官方技术参考：

- YOLO26：https://docs.ultralytics.com/models/yolo26/
- 检测数据格式：https://docs.ultralytics.com/datasets/detect/
- 训练参数：https://docs.ultralytics.com/modes/train/
- ONNX 导出：https://docs.ultralytics.com/modes/export/
