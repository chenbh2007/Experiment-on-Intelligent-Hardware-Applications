# Lab4：MNIST 手写数字识别（手写 C / CUDA SMO SVM）

本实验从底层实现了 C 与 CUDA 版本的 SMO SVM，并构建了完整的 MNIST 数据转换、数据库整理、多分类训练与测试评测流水线。

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `SVM/SVM.h` / `SVM/SVM.c` | CPU 版手写 SMO SVM |
| `SVM/cuSVM.h` / `SVM/cuSVM.cu` | CUDA 加速版 SMO SVM |
| `getRawData/getRawDatafromidx.cpp` | 解析 MNIST `idx` 二进制文件（目标 `idx2raw`） |
| `getRawData/picToVec.cpp` | 将图片转为特征向量（目标 `picToVec`） |
| `setUpDataBase/setUpDataBase.cpp` | 构建训练/测试数据库（目标 `raw2db`） |
| `train.cpp` / `benchmark.cpp` | 默认 CMake 构建的 CUDA 版训练（`train`）与评测（`test`）程序 |
| `train_cpu.cpp` / `train_cpu_batch.cpp` / `benchmark_cpu.cpp` | CPU 版训练与评测源码 |
| `trainInOneGo.cpp` / `benchmarkforA100.cpp` | 一次性训练与 A100 评测变体源码 |

## 依赖

- CMake 3.22+
- C++17、C11
- OpenCV 4
- CUDA Toolkit

## 编译

```bash
cmake -S . -B build
cmake --build build -j
```

默认生成 5 个可执行文件：`idx2raw`、`picToVec`、`raw2db`、`train`、`test`。CPU 版或 A100 变体源码可按需单独编译。
