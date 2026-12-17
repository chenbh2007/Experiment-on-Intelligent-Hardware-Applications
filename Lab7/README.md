# Lab7：PCF8591 驱动、LibTorch 手势分类与自研 C++20 YOLO 手势检测

本实验包含三个部分：Linux I²C ADC/DAC 驱动、基于 LibTorch 的手势 CNN 分类与实时控灯，以及从零用 C++20 + LibTorch 实现的 34 类手势 YOLO 目标检测工程。

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `PCF8591.h` / `PCF8591.c` | PCF8591 Linux I²C 驱动（ADC 采集 / DAC 输出） |
| `SignClassifier_nn/` | 5 类 HSV 手势 CNN 训练/测试（`SignClassifier`）与实时控灯程序（`GestureControlLED`） |
| `SignClassifier_YOLO/` | 自研 C++20 + LibTorch 34 类手势目标检测训练与推理工程，详见 [SignClassifier_YOLO/README.md](SignClassifier_YOLO/README.md) |

## SignClassifier_nn 编译与运行

### 依赖

- CMake 3.18+、C++17
- LibTorch
- OpenCV
- 硬件控灯需摄像头与 `/dev/i2c-7` 上的 PCF8591（打不开 I²C 设备时会自动切换为仿真模式）

### 编译

```bash
cd SignClassifier_nn
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/libtorch
cmake --build build -j
```

### 运行

参考配置模板 [SignClassifier_nn/example_config.toml](SignClassifier_nn/example_config.toml) 准备 `config.toml` 后运行：

```bash
./build/SignClassifier config.toml
./build/GestureControlLED config.toml
```

## SignClassifier_YOLO

构建步骤、数据集格式、训练参数与 TensorBoard 日志查看方式请直接参考 [SignClassifier_YOLO/README.md](SignClassifier_YOLO/README.md)。
