# 道路检测 GPU 服务器运行记录 — 2026-11-21

## 服务器和目录

- 用户授权的 SSH 服务器：`connect.nmb1.seetacloud.com:12133`，用户 `root`。密码未写入项目文件。
- GPU：NVIDIA GeForce RTX 4090，24564 MiB；驱动 560.35.03。
- 实例标配：16 核 CPU、120 GB 内存、70 GB 数据盘。Ubuntu 20.04。
- 独立工作目录：`/root/autodl-tmp/xihe-road`。
- 独立训练解释器：`/root/autodl-tmp/xihe-road/.venv/bin/python`，Python 3.11.18。
- 已安装并验证：Torch 2.5.1+cu124、torchvision 0.20.1+cu124、Ultralytics 8.4.0、NumPy 1.26.4、Pillow 11.3.0、ONNX 1.17.0、ONNX Runtime 1.20.1。
- `pip check`、`train.py --check-env`、CUDA 矩阵乘法、CUDA torchvision NMS 均通过。
- 仅上传训练脚本、数据准备模块和官方标签，没有上传应用配置或主服务凭证。

## 数据和模型

- 图片来自官方 MIO-TCD Localization tar，期望长度 3,739,303,424 字节。分段下载完成后记录整体 SHA-256。
- 只提取 train 中有标注的 110,000 张图片。先准备 3,000 张用于 GPU 试训，再准备 36,000 张用于第一版训练。
- 使用现有转换器和验证器生成 YOLO 格式。缺少摄像头分组时显式采用 image_only 划分；不能据此声称跨摄像头泛化。
- 官方 YOLO26s 权重文件长度 20,422,725 字节，SHA-256：`646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b`。从官方发布地址获取，上传后必须核验。
- 计划参数：2 轮试训，随后最多 80 轮正式训练；640 输入、batch=8、workers=4、device=0、AMP 关闭、single_cls=False、patience=15。

## 实时查看

已启动可见 PowerShell 标签 `Xihe - Live Training`，通过受限 SSH 日志密钥查看准备与训练日志。该密钥只允许执行日志查看脚本，不能执行任意命令或转发端口，查看脚本限制新登录的使用期限为 24 小时。私钥仅位于 Git 忽略的本地 data 目录，不含服务器密码。

普通 SSH 登录后，也可运行：

```bash
cd /root/autodl-tmp/xihe-road
tail -n 50 -F logs/training.log
cat logs/pipeline-state.json
nvidia-smi
```

训练由后台进程独立执行，关闭日志窗口不停止训练。准备、试训或正式训练发生错误时，pipeline-state.json 记录 failed 并停止后续阶段。完成时记录最佳权重路径与摘要。

## 当前状态

环境已验证，官方数据包已完整下载，SHA-256 为 `0801d0ee34e7fb211945cd5ef836551efadac3a1ec876b126608ec5fbe7faab64`。已提取全部 110,000 张带标注图片。官方模型上传后 SHA-256 匹配，实际 CUDA batch=8、640 输入前向通过。

3,000 张 GPU 试训数据已完成转换与验证：训练 2,400、验证 300、测试 300。训练目标数为行人 170、车辆 7,403；验证和测试均包含两类。36,000 张正式数据已完成转换和完整校验：训练 28,800、验证 3,600、测试 3,600；对应行人目标 1,761/234/236，车辆目标 88,059/11,249/11,273。

2026-11-21 18:43:39（UTC+8）进入真实 GPU 两轮试训，batch=8、640 输入。两轮已完成，run.json 为 completed，results.csv 两行指标均为有限值；best.pt SHA-256 验证通过：`cbdc68cf730ddd66cfac898ad53903189dd0329679dccc4a8d12166fdbe459993`。试训约占 5.3 GB GPU 显存，未出现显存不足或 traceback。

2026-11-21 18:45:39（UTC+8）启动正式训练，run.json 为 running：YOLO26s、28,800 张训练图片、3,600 张验证图片、640 输入、batch=8、workers=4、GPU 0、最多 80 轮，patience=15。后台 pipeline PID 为 1792，正式训练 Python PID 为 2819。输出目录为 `/root/autodl-tmp/xihe-road/runs/yolo26s-road-v1`。训练尚未完成，当前不对最终精度或完成时间作保证。

服务器设置及环境记录已复制回本地 `data/road-detector-verification/remote-session/server-setup-record.tar.gz`。本地独立入口 14 项测试再次通过。最终运行状态以服务器日志及后续核验更新为准。
