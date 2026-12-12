# 固定摄像头交通事件校准

本目录提供从车辆轨迹生成停车超时、逆行候选、越线事件和双向计数的 Python 3.11+ 离线代码。交通实验的可选输入是已有道路权重和 ByteTrack 配置。标签、机位几何和录像由使用方准备。规则与事件评测仅用 Python 标准库。以下命令从仓库根目录运行。

## 1. 准备开发集和独立验收集

复制 [序列清单](manifest.example.json)、[机位几何](cameras.example.json) 和 [候选配置](candidates.example.json)，替换示例 ID、哈希、路径、多边形与阈值。清单中的文件路径以清单所在目录为基准。示例哈希和坐标只说明格式。

- 每个源视频占一行序列。写入稳定的 camera_id、source_video_id、文件 SHA-256、同源拍摄组 group_id、split 和原视频 time_base。一个 manifest 内视频和哈希去重，同一组不能跨拆分，独立验收摄像头与开发摄像头隔离。同一机位同期的重叠录像应先去重，以免重复计算曝光和事件。
- coverage_pts 是双人或项目约定方式审核完毕的原始 PTS 闭区间，覆盖区间内的目标事件应完整标注。起点可为非零，区间应递增、互不相交。原录像损坏、标签未复核或无法判定的区间切开排除，在数据版本记录原因。完整背景也应提供覆盖区间、空事件 JSONL。不同候选使用同一份覆盖区间。候选漏掉的画面仍计入验收分母。
- 固定机位在原图上标画简单多边形，坐标按图宽、高各自归一化，x 向右，y 向下。valid_area 和 ignore_areas 可选。每个 zone 指定 parking_s、allowed_direction 或两者。弯道分段配置允许方向。车位、等灯区和允许掉头的区域在机位几何里排除。计数线由两个有序端点组成。提前准备验收机位几何，随验证优胜配置一起冻结。镜头移动后建立新的几何版本。
- 清单可以只包含开发序列。验收可后续提交独立 test manifest。冻结文件会记录开发摄像头、拍摄组与视频哈希并检查重叠。

## 2. 人工轨迹基线与真实跟踪候选

人工轨迹、ByteTrack 输出均为每源视频一份 UTF-8 JSONL，每个已观测车辆每帧一行，按 pts 非降序，且同一个 track_id 在同 PTS 唯一。bbox_xyxy 为归一化框。预测点可标 observed=false，规则只使用观测点。跨重置的 tracker ID 加段编号。

~~~json
{"camera_id":"camera-dev","source_video_id":"video-01","source_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","time_base":"1/90000","pts":90000,"track_id":"vehicle-007","bbox_xyxy":[0.20,0.40,0.30,0.60]}
~~~

先用人工轨迹检验几何和规则。在真实录像上准备 v1、v3 或不同 ByteTrack 参数的独立输入。每次导出使用新的输出目录。检测依赖列在 [视频导出依赖](../requirements-video-observations.txt)，权重须为本地 person、vehicle 两类道路检测器。采集置信度应低于或等于 ByteTrack 的低分关联阈值。可用 --tracker 指定候选 YAML，用 --fps 改变采样节奏。

~~~powershell
python training/traffic-events/traffic.py predict --manifest data/traffic/dev.json --rules data/traffic/cameras.json --input human --split val --output runs/traffic/human-predictions.json
python training/export_video_observations.py traffic --video data/traffic/video-01.mp4 --weights data/traffic/road-v1.pt --camera-id camera-dev --source-video-id video-01 --fps 10 --device 0 --output data/traffic/exports/video-01/v1
~~~

从导出的 run.json 获取 time_base、源 SHA 和实际分析覆盖；与人工标注的原时间轴核对。tracks.jsonl 与 run.json 应保持在同一目录。评测读取已完成导出的权重、输入尺寸、采样、跟踪器和版本配置哈希，即使导出无车也要提供该文件。每个候选输入名称在所有序列中应代表相同的导出配置。

逐帧轨迹标注可以用来量化 ID 切换和提议身份映射。annotated-frames.jsonl 每个复核帧一行，含 camera_id、source_video_id、source_sha256、time_base、pts 和 status（ok 或 error），必须包含已复核的无车帧。truth 标注使用上面相同的框和轨迹格式。score_tracks.py 使用 NumPy、SciPy，--hota 另需可导入的 TrackEval。

~~~powershell
python training/traffic-events/score_tracks.py --annotated-frames data/traffic/labels/video-01.frames.jsonl --truth data/traffic/labels/video-01.vehicles.jsonl --frames data/traffic/exports/video-01/v1/frames.jsonl --tracks data/traffic/exports/video-01/v1/tracks.jsonl --output runs/traffic/video-01-v1-tracks
~~~

审核输出目录中的 object-map-candidates.jsonl，再将审核结果存入候选的 object_map。ID 切换在两段间截断。遮挡、交会、贴近的两车需对照原始帧核实，无法确认的区间留空。每行是包含两端的区间，按单个 tracker ID 不能重叠。

~~~json
{"track_id":"0:42","object_id":"vehicle-007","start_pts":90000,"end_pts":6750000}
~~~

停车和逆行从条件开始到最后持续帧的整段证据、越线的两帧穿越证据必须落在同一已审核身份区间，才能和该车真值匹配。无法对应的预测仍计入 FP，未被其他预测匹配的标签仍计入 FN。人工轨迹和人工事件实际共用 ID 时可以指定 same_ids=true。纯 predict 不需要 object_map 和 events 文件。

## 3. 标注事件真值

事件文件按源视频存放，每行一个事件。每行需有源标识、time_base、event_type、object_id、roi_or_line_id 和三个整数时间。以下为一个停车 60 秒后的超时标签。eligible_range_pts 可选，表示人工复核后可接受的达标时间区间。建议同时归档 visibility、uncertainty、annotation_version 和截断信息。

~~~json
{"camera_id":"camera-dev","source_video_id":"video-01","source_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","time_base":"1/90000","event_type":"parking","object_id":"vehicle-007","roi_or_line_id":"curb","event_start_pts":90000,"eligible_pts":5490000,"eligible_range_pts":[5481000,5499000],"event_end_pts":6750000,"left_censored":true,"right_censored":false,"visibility":"clear","annotation_version":"review-v1"}
~~~

- parking 和 wrong_way 分别表示停车超时和逆行候选。event_start_pts 是条件开始的首个可见点，eligible_pts 是持续条件达到的时间，event_end_pts 是最后可观察的满足时间。录像从停车中途开始，只能确认可见区间，标 left_censored。末尾仍停车标 right_censored。跨无法复核缺口的事件裁至各自覆盖区间。
- line_crossing 使用同一个原帧 PTS 填写三个时间，并增加 direction，取 positive_to_negative 或 negative_to_positive。按端点 A→B 计算图像坐标叉积 (B−A)×(P−A) 的符号。示例竖线从上向下，车辆从画面左向右穿过是 positive_to_negative。

## 4. 选择候选并冻结验收

~~~powershell
python training/traffic-events/traffic.py calibrate --manifest data/traffic/dev.json --rules data/traffic/cameras.json --grid data/traffic/candidates.json --output runs/traffic/frozen-v1.json
python training/traffic-events/traffic.py evaluate --manifest data/traffic/held-out.json --frozen runs/traffic/frozen-v1.json --output runs/traffic/test-v1.json
python training/traffic-events/traffic.py predict --manifest data/traffic/new-video.json --split test --frozen runs/traffic/frozen-v1.json --output runs/traffic/new-video-predictions.json
~~~

T0 可给 human 单独建立一个候选文件进行评分。T1 用相同跟踪和规则比较道路权重，T2 固定权重比较跟踪阈值和采样频率，T3 固定轨迹配置比较规则容忍量。候选文件按预先约定的顺序列出完整组合。calibrate 仅读取 val 轨迹及真值，按有真值类别的宏平均事件 F1 选配置，同分时选全部类别 FP 较少者，再同分保留先列候选。无任何正例会报错，单类没有真值的结果单独保留。逐类门槛与业务误报成本需结合报告审核。

evaluate 只接受验证冻结包，使用其中的机位配置、检测与跟踪配置摘要、规则参数和评分代码摘要。输出列出测试输入哈希、逐源证据、匹配对、多报、漏报、按摄像头的统计和全局指标。对已配置机位的新视频可直接用 predict，提供同一命名输入及其真实 run.json。输出文件都使用新路径。

## 规则和指标口径

如果人工轨迹上的事件判定良好，而检测轨迹上的误差集中在车辆漏检，可将新机位车辆、行人样本按原道路口径准备为 `person, vehicle` 两类，调用已有的 [道路模型训练入口](../road-detector/train.py) 微调。正式运行前可先查看参数或做数据检查。

~~~powershell
python training/road-detector/train.py --data data/road/camera-domain/dataset.yaml --model data/road/trained/yolo26s-road-v1/weights/best.pt --output runs/road-camera-adapt --preset person-focus --epochs 25 --patience 8 --batch 16 --workers 4 --device 0 --dry-run
~~~

这里借用现成的低学习率微调预设 `person-focus`（AdamW，初始学习率 0.00015）。数据同时保留原道路样本和新场景的人、车标注。执行训练时去掉 `--dry-run`，再用新权重导出相同验证录像并加入交通候选清单比较。

| 参数 | 默认值 | 含义 |
|---|---:|---|
| max_gap_s | 0.75 秒 | 相邻已观测位置超过此间隔即结束连续片段；跨覆盖区间总是结束 |
| stationary_radius | 0.012 | 归一化图像中，框底边中心相对本次静止锚点的容许位移 |
| wrong_way_step | 0.01 | 忽略小于该归一化位移的抖动 |
| wrong_way_angle_deg | 120° | 有效运动段与机位允许方向的最小反向夹角 |
| wrong_way_distance | 0.06 | 相对逆行起点沿反向轴的最小净位移 |
| wrong_way_duration_s | 2 秒 | 连续反向运动最短时长 |
| wrong_way_idle_s | 1 秒 | 超过此时长仍无有效运动即结束反向段 |
| line_band / line_rearm | 0.015 / 0.035 | 到达对侧确认的垂直距离、允许下次计数前须重新远离的距离 |

持续时间按原 PTS 计算，在达到阈值的第一个实测点触发。停车时长由机位每个区域的 parking_s 固定。方向判定按车道分区。计数逐段检查实际观测轨迹是否穿越有限线段，确认时刻另存 confirmed_pts，穿越记录保留相邻原帧。区域外或忽略区域会中断规则。逐机位固定容忍量可写入该机位的 parameters，优先于候选参数；通用搜索项保存在候选 parameters。

停车和逆行使用 [eligible_pts, event_end_pts] 的时间 IoU ≥ 0.5。越线要求同线同向，且相对标注时刻或人工容许区间误差 ≤ 1 秒。各类别都要求同源、同区和同对象。有效匹配采用最大基数的一对一分配，未匹配的多段报警分别计为多报。报告含事件 P/R/F1、基于事件数量的 Wilson 区间、FP/覆盖摄像头小时、达标误差及延迟 P95。Wilson 区间按事件估计，跨机位泛化可查看逐机位结果。

越线计数按源视频首个审核 PTS 对齐，每 900 秒、每线、每方向出一行，同时记录实际曝光秒数。局部覆盖的时段也计入汇总，审核时可按 exposure_s 分层。报告输出 MAE、WAPE（比例）、无车时段误计数。真值总数为零时 WAPE 为 null。按原始预测统计计数，ID 对应不明对事件 P/R 的影响在多报和漏报中体现。这里的位移为图像尺度，实际车速需另做道路标定。
