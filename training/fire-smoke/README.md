# 火焰与烟雾检测训练

本目录是独立的 Python 3.11 训练包。统一类别为 `0=fire`、`1=smoke`。以下 PowerShell 命令都在本目录运行。例子中的 `D:/fire` 是使用者准备的数据、权重和输出位置。权重需来自可信来源。

## 准备环境和权重

在单 GPU 训练机上选择与驱动匹配的 PyTorch 构建。以下是设计使用的 CUDA 12.4 环境，CPU 机器可把该索引换成 CPU 索引，后续训练和评测使用 `--device cpu`。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python train.py environment
```

将通用 YOLO26s 或 YOLO26n 的本地检测权重放在 `D:/fire/weights/`。真实训练会检查任务类型、初始类别并记录权重 SHA-256。训练日志、检查点和代码均可留在该机器，应用项目无需安装这些依赖。

## 从原始标注制作数据集

每个来源先确认本地版本的原始类别顺序、获取方式和授权状态。把下面结构保存到 `D:/fire/sources.json`，并替换示例文字。示例适用于已核对为 `0=smoke, 1=fire` 的 D-Fire 副本。新来源单独增加一个键和自己的映射。

```json
{
  "dfire": {
    "version": "填写本地发布版本或包摘要",
    "access": "填写来源、获取日期及许可记录位置",
    "license": "填写核实的许可、限制或待核实状态",
    "class_map": {"0": "smoke", "1": "fire"}
  }
}
```

对已经整理的 YOLO 目录，使用同目录的索引工具批量生成清单。只有已核对并接受源标注的审核者才使用 `--accept-source-labels`。有机位、视频或保守聚类信息时提供分组表。只有官方 train/test 时，可用分组表从官方 train 划出 val。索引工具的 `--help` 说明分组表格式。去掉 `--groups` 后按图片身份分组的行会被标为 `image_only`，不能支持跨机位独立性结论。

```powershell
python index_yolo.py --root D:/fire/DFire --output D:/fire/inventory.jsonl --source dfire --annotation-version release1 --reviewer publisher --accept-source-labels --groups D:/fire/groups.csv
```

也可手工提供 UTF-8 的 `inventory.jsonl`，每行一个对象，图像和标签路径相对于该清单，也接受绝对路径。示例只展示一行。

```json
{"source":"dfire","image":"DFire/train/images/example.jpg","label":"DFire/train/labels/example.txt","split":"train","group_id":"cluster-004","group_basis":"source","source_video_id":"archive-007","review":"complete","reviewer":"review-02","annotation_version":"v1"}
```

每行需要 `source, image, label, split, group_id, review, reviewer, annotation_version`。可另外填写 `camera_id, source_video_id, event_id, source_sha256, group_basis`。机位、源录像、事件、转载簇的 ID 在所有来源和所有阶段保持一致。未知 ID 省略，不要给无关样本共用「unknown」或把不同来源的同一事件重命名。先按上述组冻结 train/val，可加 test。相邻帧、转码、裁剪和转载件应人工归到同组。

原标注每行是源类别及归一化的中心坐标和宽高。正样本用 `review=complete`，同帧火与烟分别标全。确认过的负样本用 `review=verified_negative` 且有实际的空标签文件。待复核烟气、漏标和缺失文件需先处理。图片使用已校正方向的 PNG/JPEG/WEBP/BMP。正确处理 EXIF 方向后同步变换标注。

```powershell
python dataset.py prepare --sources D:/fire/sources.json --inventory D:/fire/inventory.jsonl --output D:/fire/sets/f1 --dry-run
python dataset.py prepare --sources D:/fire/sources.json --inventory D:/fire/inventory.jsonl --output D:/fire/sets/f1
python dataset.py validate --data D:/fire/sets/f1
```

准备器检查源映射、审核状态、越界框和重复像素，并比较跨集合的已知分组、源文件摘要和近重复画面。近重复筛查结合 dHash、宽高比和 8×8 RGB 缩略图，可提示部分压缩或缩放变体。裁剪、镜像、复杂编辑仍需人工核对来源。命中会给出组 ID 或图片供复核。输出包括可搬运的 `dataset.yaml`、图片列表、转换后的 YOLO 文件、`manifest.jsonl`、`sources.json` 和 `summary.json`。摘要列出每个集合的两类框数、经审核的负例数、两类同帧数和仅按图片分组的图片数。train 需含两类，val 至少一张，test 可后补。某集合缺负例时仍能准备，完整录像误报能力另行评估。

`--dry-run` 读取实际输入做审计并打印摘要，不写入输出、不加载模型。正式准备、训练、评测和导出均需新的输出目录。准备失败时可能留下部分文件，修正输入后选用新目录。验证器要求完整的清单、摘要、类别和内容摘要一致。

## 试训、基线和道路领域微调

先用分组完成的 500～1,000 张真实样本准备独立的 `sets/f0` 试训集，再训练完整基线。为道路微调另备同一类别口径的 `sets/f2`，纳入道路正例、车灯反光、扬尘、已核实排气等干扰以及需要回放的原样本。

```powershell
python train.py start --stage smoke-test --weights D:/fire/weights/yolo26s.pt --data D:/fire/sets/f0 --output D:/fire/runs/f0 --dry-run
python train.py start --stage smoke-test --weights D:/fire/weights/yolo26s.pt --data D:/fire/sets/f0 --output D:/fire/runs/f0
python train.py start --stage baseline --weights D:/fire/weights/yolo26s.pt --data D:/fire/sets/f1 --output D:/fire/runs/f1
python train.py start --stage domain --parent-run D:/fire/runs/f1 --weights D:/fire/runs/f1/weights/best.pt --data D:/fire/sets/f2 --output D:/fire/runs/f2
```

`smoke-test` 是两轮管线试训，两类都参与。baseline 默认 80 轮、patience 15、AdamW、lr0=0.001。domain 默认 25 轮、patience 8、lr0=0.0001，加载已有火烟两类头。`--parent-run` 会核验权重哈希，沿父系数据清单复查跨阶段泄漏，因此原数据目录须可读取。外部火烟权重可省略该参数，训练报告记录此前来源独立性未核实。各阶段默认 FP32、640 输入、batch 16、workers 4、seed 42、mosaic 0.25、水平翻转 0.5、关闭 mixup 与垂直翻转。命令支持 `--epochs --imgsz --batch --workers --seed --device`。比较 960、n 模型或新种子时保持其余设置一致，另用新的输出目录。

训练终端显示 loss、显存、进度，每轮存盘时打印每类验证指标和预计剩余时间。`training.log` 保存日志，`results.csv` 保存逐轮损失和整体指标，`args.yaml` 保存 Ultralytics 的完整参数。`run.json` 记录环境、种子、阶段、数据身份、初始及最终权重哈希和最佳检查点的逐类验证结果。`weights/best.pt` 为验证适应度最佳权重，`weights/last.pt` 为末轮权重，`weights/resume.pt` 保留最近成功存盘轮的优化器和 EMA。

中断后在原路径执行恢复命令。程序检查两个文件所属的 run、数据路径、版本、优化器和 EMA，并选择已保存轮次较新的有效检查点。同轮优先采用原子写入的 `resume.pt`。若在 Ultralytics 写完 `last.pt` 后中断，则可从该文件恢复。选择结果写入 `run.json` 的 `resume_checkpoint`。两个文件都没有完整轮次时需另开 run。

```powershell
python train.py resume --run D:/fire/runs/f2
```

## 图片评测与连续录像选型

```powershell
python evaluate.py --weights D:/fire/runs/f2/weights/best.pt --data D:/fire/sets/f2 --split val --output D:/fire/eval/f2-val
```

`metrics.json` 给出 fire、smoke 各自的实例数、P/R、AP50、AP50–95 和各阶段毫秒/图。图片 P/R 使用固定版本 Ultralytics 验证曲线的工作点，采集下限 0.001。某类没有真值时该类指标为 null。独立 test 已冻结且确实存在时，显式选择 `--split test` 并另设输出目录。

连续验证录像的观测导出使用 [export_video_observations.py](../export_video_observations.py)，候选权重、分数阈值、误报/摄像头小时和首次可见边界的评测见 [时序校准](temporal.md)。对每份候选权重分别导出观测、校准时序阈值，使用同一组冻结的验证源帧、标注和评分协议。

```powershell
python select_model.py --candidate D:/fire/runs/f1/weights/best.pt D:/fire/profiles/f1.json --candidate D:/fire/runs/f2/weights/best.pt D:/fire/profiles/f2.json --output D:/fire/selected/final
```

`--candidate WEIGHTS VAL_PROFILE` 可重复。选型工具核验权重摘要与验证数据身份，比较误报、召回等业务指标，在新目录中生成 `selected.pt`、`temporal-profile.json` 和记录候选比较结果的 `selection.json`。独立测试使用该包冻结的权重和阈值。

## 导出固定尺寸 ONNX

```powershell
python export_onnx.py --weights D:/fire/runs/f2/weights/best.pt --data D:/fire/sets/f2 --imgsz 640 --output D:/fire/export/f2-640
```

导出使用 CPU、FP32、batch 1、opset 17，生成 `model.onnx` 和 `export.json`。使用 `--data` 时先核对 ONNX 结构与类别元数据，再对比同一批验证图片的类别、原图像素坐标和置信度，最后在完整 val 上对比两类 AP50 与 AP50–95。默认每种标签组合最多 16 张，坐标误差上限 1 像素、置信度差 0.001、AP 绝对差 0.005。需两类都有实际预测；可用 `--images-per-group` 扩大验证图片范围。校准前可冻结 `--xy-tol --conf-tol --ap-tol`。通过后报告为 `parity_passed`。省略 `--data` 只进行结构和元数据检查，状态为 `exported_without_runtime_parity`。保留失败报告用于定位差异。

## 回归用例

`python -m unittest test_fire_training` 使用临时合成样例测试转换、分组与像素泄漏、未审核负例、可选 test、数据篡改、逐类指标索引和框坐标数值对比。执行真实数据集试训、视频回放和 GPU 环境验收时使用上面的独立命令和经过审核的数据。
