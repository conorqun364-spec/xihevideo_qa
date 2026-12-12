# 为交通事件和烟火检测准备录像观测

在仓库根目录执行以下示例。请将示例中的源视频、机位和权重路径替换成实际值。Python 3.11 的训练环境使用与硬件匹配的 PyTorch 和 torchvision；视频解码、检测和跟踪依赖列在 [requirements-video-observations.txt](requirements-video-observations.txt)。

| 要做的实验 | 输入 | 下一步 |
|---|---|---|
| 停车超时、逆行、按方向越线计数 | 道路两类权重、录像、机位规则、事件标注 | [交通规则校准与测试](traffic-events/README.md) |
| 训练明火和烟雾检测器 | 带框图片、已确认的负样本、来源类别映射 | [烟火数据准备与训练](fire-smoke/README.md) |
| 选择烟火事件阈值 | 训练得到的权重、连续录像、带源时间的事件标注 | [烟火时间校准](fire-smoke/temporal.md) |

## 从录像导出

```powershell
python training/export_video_observations.py traffic --video data/video/clip-a.mp4 --weights data/road/trained/yolo26s-road-v1/weights/best.pt --camera-id cam-a --source-video-id clip-a --fps 10 --device 0 --output runs/tracks-v1/clip-a
python training/export_video_observations.py fire-smoke --video data/video/clip-a.mp4 --weights runs/fire-baseline/weights/best.pt --camera-id cam-a --source-video-id clip-a --device 0 --output runs/fire-frames/clip-a
```

交通分支要求权重类别顺序为 `person, vehicle`。只将车辆框输入 Ultralytics 8.4.0 的 BYTETracker。每个时间格选该格内第一张实际源帧，每个已选帧都推进跟踪器，包含没有观测到车辆的帧。源帧节奏有间隙、画面尺寸改变或遇到损坏帧时，后续轨迹使用新的分段编号。输入视频的可用帧率宜达到 `--fps`。校准 5 FPS 和 10 FPS 时分别导出并保留两个候选。机位角度在文件中发生切换时，按固定机位拆分录像并使用对应几何配置。

默认从 `--conf 0.05` 收集检测。可使用 `--tracker` 指定完整的 ByteTrack YAML 来比较参数。烟火分支要求 `fire, smoke` 类别顺序，默认处理全部解码帧，支持 `--fps 5` 做粗采样。两个分支都记录帧自带的整数 PTS 和 time_base。对于多视频轨文件，`--video-stream` 指定第几个视频轨，从 0 开始。默认按解码画面的方向标注几何坐标。

导出使用新的输出目录。读取 `run.json` 的 `status=completed` 后再消费结果。该文件记录权重摘要、检测设置、跟踪参数、源摘要、已分析帧数及 `coverage_pts`。覆盖区间的端点均为原始 PTS，区间内的实际采样密度以 `frames.jsonl` 为准。文件解码或推理失败时，诊断信息保存在失败目录，可用新目录重试。

- `frames.jsonl` 包含帧身份、状态及归一化框和分数。已检查的空帧有 `detections: []`，检测器无效几何计数在 `invalid_geometry_count` 中。采样帧标记损坏时记录 `status: error`。
- 交通分支另写 `tracks.jsonl`，每行对应一次实际车辆关联观测，包括 `track_id`、`bbox_xyxy`、PTS 和来源。该 ID 在当前视频和当前跟踪配置内有效。
- 所有源时间的换算均为 `PTS × time_base`。如需相对播放器起点的时间，先减去原轨起始时间。

## 小烟雾切片实验

烟火导出可加 `--tile-size 768 --tile-overlap 0.2 --tile-batch 4 --tile-merge-iou 0.5`。
它保留整图检测，按固定网格增加烟雾局部检测，将框映射回原图后去重；火焰只使用整图结果。
`run.json` 会记录切片参数和适配代码摘要，帧时间仍取原视频 PTS。默认 `--tile-size 0` 关闭切片。

切片会增加推理耗时和误报。2026-11-29 的现有权重对照中，在烟雾误报框不超过基线 43 个时，
切片的小烟雾检出没有超过基线 12/27；因此应完成裁剪补充训练及同误报预算复测后，再决定是否启用。
训练补充脚本为 `training/smoke_crops.py`，只从训练分区生成局部图，保留来源、父图和全部可见类别标注。

## 比较交通轨迹与人工标注

对每个独立视频准备 `annotated-frames.jsonl`，逐行给出人工实际检查的源帧，以便把漏检与无标注区分开。每行字段为 `camera_id, source_video_id, source_sha256, pts, time_base, status`，其中 `status=ok` 表示整帧车辆标注完整，含零车辆帧。另建 `truth-tracks.jsonl`，采用与导出车辆轨迹相同的字段，`track_id` 填人工车辆 ID。标注和预测的机位、原文件摘要、PTS 必须对应。跨候选比较应使用同一份人工标注帧清单，模型漏掉的已标注帧计入漏检。

```powershell
python training/traffic-events/score_tracks.py --annotated-frames data/labels/annotated-frames.jsonl --truth data/labels/truth-tracks.jsonl --frames runs/tracks-v1/clip-a/frames.jsonl --tracks runs/tracks-v1/clip-a/tracks.jsonl --output runs/track-eval/clip-a
```

`metrics.json` 包含一对一框匹配、IDF1、身份切换、轨迹碎片和未匹配时长，默认阈值为 IoU 0.5。最长未匹配时长由连续有人工作为真值但无匹配车辆的首末帧计算。需要 HOTA 时可在具有 TrackEval 的环境加上 `--hota`。`object-map-candidates.jsonl` 给出按框匹配得到的 ID 对应区间。复核并修正遮挡、相邻车和换 ID 的区间后，可作为交通事件清单中的 `object_map`。交通时序规则使用原轨迹，人工映射只用于计算评测指标。

解码时间依据见 [PyAV 时间说明](https://pyav.org/docs/stable/api/time.html)。跟踪度量定义和 HOTA 实现见 [TrackEval](https://github.com/JonathonLuiten/TrackEval)。
