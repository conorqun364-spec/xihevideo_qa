# 独立训练入口与本机环境验证（2026-11-21）

## 交付

- 独立训练文件：`training/road-detector/train.py`，不导入主项目包；已验证复制到仓库外用隔离 Python 执行 help 和 dry-run。
- Windows 入口：`training/road-detector/train.cmd`，自动调用相邻虚拟环境，无需手动激活。
- 配置脚本：`training/road-detector/setup-env.ps1`。本机独立环境位于 `training/road-detector/.venv`，与应用环境隔离。
- CPU 直接依赖记录：`requirements-cpu.txt`；全部 46 个已安装包的版本快照：`reports/road-training-environment-20261121.txt`。快照不是跨平台锁文件。

## 实际环境

| 组件 | 验证版本 |
| --- | --- |
| Python | 3.11.14 |
| torch | 2.5.1+cpu |
| torchvision | 0.20.1+cpu |
| ultralytics | 8.4.0 |
| numpy | 1.26.4 |
| opencv-python | 4.11.0.86 |
| Pillow | 11.3.0 |
| onnx | 1.17.0 |
| onnxruntime | 1.20.1 |

本机 CPU 为 Intel Core i7-11700，未检测到 NVIDIA GPU。CUDA 不可用；`--device auto` 选择 CPU，显式请求不可用 GPU 时停止。CPU 环境用于开发和流程验证。租赁 GPU 服务器后须安装与其 CUDA 环境匹配的 Torch，不能直接复制本机虚拟环境。

## 已执行验证

- `setup-env.ps1` 完整执行，退出码 0。`uv pip check` 检查 46 个包，无依赖冲突。
- `train.cmd --check-env` 退出码 0：张量运算、torchvision NMS、ONNX Runtime 导入和 provider 查询通过。
- 新训练环境：`python -m pytest tests/road_training -q --tb=short`，**52 passed**，包含 14 项独立入口用例。
- 应用环境最终回归：`python -m pytest tests/road_training tests/model_tools -q --tb=short --junitxml=reports/road-training-standalone-20261121.xml`，**177 passed，2 条已有依赖弃用提示**（Starlette/httpx、audioop），退出码 0。
- 在仓库外调用绝对路径 `train.cmd --help`，退出码 0，确认启动脚本不依赖当前工作目录。
- `scripts/verify-road-detector-runtime.py` 在新训练环境退出码 0：真实 YOLO 数据加载、3 张合成留出图片的 CPU 推理、ONNX 导出、`onnx.checker` 和 ONNX Runtime 前向执行通过。输出形状为 `[1, 84, 6]`；记录在 `data/road-detector-verification/env-20261121/verification.json`。导出产生库内 advanced-indexing 提示，验证未发现执行失败；未断言数值一致性。
- 修复后的独立入口完成 **1 epoch 的真实 CPU 训练**，24 张合成训练图片、3 张验证图片，图像尺寸 64、batch 4、workers 0；训练及验证退出码 0。
- 用故意保留 `single_cls=True` 的本地 YOLO26n 测试检查点启动上述训练，实际参数被固定为 `single_cls=False`，生成的 best.pt 类别仍为 `{0: person, 1: vehicle}`。对应回归先观察到失败，再修复并通过。
- 最终 `run.json` 状态为 completed；重新加载 best.pt 检查 task/classes，核对权重 SHA-256，results.csv 的 1 行指标均为有限数。记录在 `data/road-detector-verification/training-env-20261121-final/verification.json`。

上述图片和随机起始权重仅用于验证环境与代码，指标不代表道路检测效果。完整道路图片数据尚未下载，本次没有训练可投产的道路检测模型，也没有切换现有问答服务的检测器。

## 使用

在仓库根目录执行：

```powershell
training/road-detector/train.cmd --check-env
training/road-detector/train.cmd --help
# 准备好真实数据后执行；此路径是待准备的数据位置
training/road-detector/train.cmd --data data/road/mio-v1/dataset.yaml --output data/road/runs/local-v1 --dry-run
```

完整的数据准备和服务器使用说明见 `training/road-detector/README.md`。
