# 交通事件与烟火训练代码实施清单

依据 [11 月 22 日训练方案](../specs/2026-11-22-traffic-fire-smoke-training-design.md)。本次交付两套离线训练代码。验证限于读取和静态检查，训练与验收数据由使用者在实际运行时提供。

1. 在 `training/traffic-events` 实现基于原始 PTS 和固定机位几何配置的停车、逆行、越线规则。用有标注录像比较道路权重、ByteTrack 参数与规则参数，并冻结验证集的选择。
2. 在 `training/fire-smoke` 实现标签转换与分组检查、专用权重微调、逐类评估、ONNX 导出及基于连续录像的阈值校准。
3. 在 `training/export_video_observations.py` 统一从原始视频解码，供两个训练包准备逐帧输入。交通分支连接 YOLO 与真实 ByteTrack。烟火分支保存每个已分析帧的两个类别、分数和原视频 PTS。
4. 在 `training/traffic-events/score_tracks.py` 对人工轨迹和检测轨迹按相同视频、PTS 和框重叠进行匹配，报告检测、关联和 ID 切换并生成可供审核的身份映射。
5. 对照本地锁定的 Ultralytics API 和两个输入格式核查接口，用 Python 解析代码、检查配置示例和新文件。标注数据、训练作业、部署和实测指标归入后续运行阶段。
