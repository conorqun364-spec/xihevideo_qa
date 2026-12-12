# 烟火视频时序校准与冻结评测

`video_calibration.py` 消费固定检测器导出的逐帧 JSONL。F5 仅用 `val` 视频选择 fire、smoke 各自的规则。F6 读取已冻结的规则对 `test` 视频评分，再汇总独立训练种子的波动。该脚本仅依赖 Python 3.11 标准库。

## 1. 准备连续录像和事件标注

每个原视频对应一个 JSONL 文件和一个清单条目。在同一清单中，验证、测试机位、源视频、源文件摘要和声明的同源分组必须互斥。独立维护两个清单也可以，评测时会与冻结配置中保存的验证集身份再次比对。同一机位的录像时间应互不重叠，避免重复累加摄像头小时。

下面是 `videos.json` 的一个条目示例。示例中的 SHA 仅展示格式，应替换成真实来源、权重及导出参数的摘要。正式校准至少需要每类一个验证真值，以及具有正观测时长的完整无烟火验证录像。

```json
{
  "weights_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "detector_profile_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
  "collection_confidence": 0.05,
  "max_observation_gap_seconds": 0.5,
  "sequences": [
    {
      "source_video_id": "road-17-night",
      "camera_id": "road-17",
      "group_id": "road-17-original-recording-1",
      "source_sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
      "split": "val",
      "frames": "frames/road-17-night.jsonl",
      "start_pts": 9000,
      "end_pts": 909000,
      "time_base": [1, 90000],
      "events": [
        {"event_id":"f01","class":"fire","start_pts":50400,"onset_latest_pts":54000,"end_pts":600000,"xyxy":[0.31,0.41,0.42,0.55]},
        {"event_id":"s01","class":"smoke","start_pts":45000,"end_pts":800000,"xyxy":[0.30,0.24,0.47,0.42]}
      ]
    }
  ]
}
```

- `start_pts`、`end_pts` 是拟评测原始录像区间的左、右边界（可取首、尾帧），用同一原始整数时基，允许非零起点。应从源资料独立核对区间，导出中途失败时仍保留真实录像边界。单帧片段没有可用时长。
- `group_id` 可选，用于同事件、同来源重剪等近重复资料。相同分组保持统一且填写完整。每份清单的所有帧文件均对应顶部指定的同一权重、导出参数和采集置信度下限。帧文件路径以清单位置为基准。
- `events` 必须完整标注两类独立可见事件。人工审核过的纯背景片段写 `[]`，未标注片段应先完成审核。事件的 `xyxy` 是可见源区域的归一化框，在事件期间应对确认帧有代表性。同一时刻的不同空间事件分别标注。空间区域明显移动的场景需要先约定标注口径。
- `onset_latest_pts` 可选，与 `start_pts` 构成人工可见起点的不确定区间。省略时采用单点起始标注。入镜时已存在的目标设置 `"left_truncated": true`，仍参与召回和精确率评测，延迟与起点偏差统计排除该事件。

## 2. 逐帧导出格式

下列为同一源视频的三行。每个实际分析帧各写一行，包括检测为空的帧。保留严格递增的原始整数 PTS 和唯一字符串帧 ID，勿按抽帧序号重新编号时间戳。

```jsonl
{"source_video_id":"road-17-night","source_sha256":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc","weights_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","detector_profile_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","collection_confidence":0.05,"frame_id":"frame-1","pts":9000,"time_base":[1,90000],"status":"ok","detections":[]}
{"source_video_id":"road-17-night","source_sha256":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc","weights_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","detector_profile_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","collection_confidence":0.05,"frame_id":"frame-2","pts":27000,"time_base":[1,90000],"status":"error","detections":[]}
{"source_video_id":"road-17-night","source_sha256":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc","weights_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","detector_profile_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","collection_confidence":0.05,"frame_id":"frame-3","pts":45000,"time_base":[1,90000],"status":"ok","detections":[{"class":"smoke","score":0.37,"xyxy":[0.30,0.24,0.47,0.42]}]}
```

`status=error` 表示该帧未成功检查，检测列表为空。每个框的 `class` 为 `fire` 或 `smoke`，`score` 介于 0 和 1 之间，`xyxy` 为全图归一化坐标。采集下限须小于等于所有待选阈值，以保留弱阳性。哈希、采集下限或时间基与清单不一致会终止评分。导出器额外提供的 `camera_id` 会与清单核对。成功帧可统一提供非负整数 `segment`，编号变化时强制分段，缺失帧、画面几何变化等已知断点因此也会切断证据及背景计时。

## 3. 在验证集选参数

在本目录运行下列命令。`--seed` 填生成该权重的训练种子。

```powershell
python video_calibration.py calibrate --sequences videos.json --seed 17 --output profiles/seed17.json
```

可追加 `--training-manifest path/to/manifest.jsonl`，读取图像数据准备器生成的清单。多阶段微调时每份训练清单可各传一次。程序将图像训练行与视频验证集比对，冻结已有图像训练和验证记录的来源身份，并在视频验收时排除两者。比对字段包括机位、来源视频 ID、原视频摘要以及同源分组，只能核对双方实际提供的字段。未提供该参数时需另行核查图像与视频的数据交叉。

默认扫描候选阈值 0.10、0.25，确认阈值 0.45、0.65，支持帧持续时间 0.25、0.5、1.0 原视频秒。两类可使用不同网格。可将以下内容保存为 `grid.json`，在命令末尾加入 `--grid grid.json`。省略的类别和字段使用默认值。

```json
{
  "protocol": {"association_iou":0.15,"truth_iou":0.10,"max_association_gap_seconds":0.6,"max_strong_gap_seconds":0.5,"tail_grace_seconds":0,"background_limit_per_hour":0.1},
  "classes": {
    "fire":{"candidate_threshold":[0.10,0.25],"confirmation_threshold":[0.45,0.65],"min_duration_seconds":[0.25,0.5]},
    "smoke":{"candidate_threshold":[0.10,0.20],"confirmation_threshold":[0.40,0.60],"min_duration_seconds":[0.5,1.0]}
  }
}
```

同类候选按相邻检测框 IoU 从大到小关联，时间差受 `max_association_gap_seconds` 限制。一组每帧最多归入一个框。第一个达到候选阈值的帧保存在 `first_detected_pts`。当至少两帧达到确认阈值，强证据间隔均在 `max_strong_gap_seconds` 内，首尾时间差又达到最短持续时间时，最后一帧记为 `confirmed_pts`。弱证据可维持同一空间组。一旦确认，后续支持计入同一个事件。缺口或超过关联间隔会重新建组。事件级报告同时保留未达到确认条件的候选。

已满足背景误报上限的规则，按召回、精确率、候选起点区间偏差 P95、确认延迟 P95、背景误报率依次排序。若都未达上限，先选误报率最低的规则，并写入 `validation_background_gate_passed=false`。各项仍持平时采用网格输入顺序。冻结文件包括两个类别的规则、完整网格结果、计分协议、权重与导出指纹、验证来源。

`validation_cohort_sha256` 表示本次验证所用来源身份、源时间基与起止 PTS、事件标注、实查 PTS、成功状态及分段编号的摘要，可用于核对不同候选权重是否在同一批标注和采样帧上比较。

## 4. 冻结后评测和跨种子汇总

```powershell
python video_calibration.py evaluate --sequences videos.json --profile profiles/seed17.json --output reports/seed17-test.json
python video_calibration.py summarize --reports reports/seed17-test.json reports/seed23-test.json --output reports/test-seeds.json
```

每个种子从对应权重独立导出逐帧结果，先在验证集校准，再对相同的留出录像评测。留出集不参与网格排序。跨种子汇总检查种子与权重互异、标注与实际采样 PTS/状态一致、计分和覆盖协议一致，输出可用种子的均值、样本标准差及各指标的缺失个数。种子、基础训练配置和可比的推理设置由实验负责人记录。

- 预测确认 PTS 必须落在同类人工可见区间至事先设定的尾部宽限内，且确认框与该源区域 IoU 达标。每个源视频、类别内按最大匹配数一对一计分。可行边优先按框 IoU、较近的标注起点排列。重复报警计 FP，未检测和未覆盖导致的漏报均计 FN。
- 背景误报率为纯背景片段上的确认数除以有效摄像头小时。只有相邻成功分析帧且间隔不超过 `max_observation_gap_seconds` 才累积时长。显式错误、长采样间隔及未覆盖的头尾区间另计，保留原 PTS 端点和缺口原因。正常采样间隔内仍可能出现短暂目标。原始 JSONL 可用于核查每一张实际检查帧。若无有效背景小时，比率输出 `null`。
- 延迟以确认 PTS 减标注起点计算。对不确定起点保留非负延迟上下界，总表 P50、P95 使用保守上界和最近秩分位数。候选偏差按候选 PTS 到人工起点区间的距离计算，落在区间内为 0。汇总同步提供 TP、FP、FN 及可计时匹配数，便于辨认漏检或左截断样本。
- 每个检测事件的 `first_visible_interval` 保持 `null`。若要报告全片首次可见，需要回查此前原帧、遗漏区间和相邻可见边界，另存人工复核记录。
