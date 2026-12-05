# 人工智能实验

人工智能课程平时实验与课程项目代码库。硬件部分主要面向华为 Atlas 200I DK A2 开发板和 Pioneer600 扩展板，算法与训练代码大多用 C/C++、CUDA 和 LibTorch 从底层实现。课程任务要求见 [ailab.pdf](ailab.pdf)。

## 目录总览

| 目录 | 内容 | 主要依赖 / 硬件 |
| --- | --- | --- |
| [Lab1/](Lab1/) | 猜拳对战客户端、对局数据整理、马尔可夫预测、手写 C 版 SMO SVM 与融合策略 | GCC、cJSON；在线对战需连接课程服务器 |
| [Lab2/](Lab2/) | BMP280 I²C 温压采集，CPU / CUDA 核 K-means（多项式核、RBF 核、扩散核）与 PPM 绘图 | GCC；传感器需 Linux I²C 与 BMP280，GPU 版需 CUDA + cuBLAS |
| [Lab3/](Lab3/) | 颜色空间转换、透视变换、轮廓提取、霍夫圆检测与 CUDA 图像自动矫正 | C++17、CMake 3.22+、OpenCV 5.0；`AutoReform` 另需 CUDA |
| [Lab4/](Lab4/) | MNIST 手写数字识别，基于手写 C / CUDA SMO SVM（含数据转换、训练与评测） | C++17、CMake 3.22+、OpenCV 4、CUDA（另有 CPU 版源码） |
| [Lab6/](Lab6/) | Haar 级联人脸/人眼检测、人脸隐私保护、CAMShift 目标跟踪 | C++17、CMake、OpenCV（含 `highgui` / `videoio`）；实时检测需摄像头与级联 XML |
| [Lab7/](Lab7/) | PCF8591 I²C 驱动、LibTorch 手势 CNN 分类与实时控灯、自研 C++20 YOLO 手势检测 | CMake、LibTorch、OpenCV 4；控灯需摄像头与 I²C，YOLO 另需 CUDA、cJSON（见[子目录文档](Lab7/SignClassifier_YOLO/README.md)） |
| [Lab8/](Lab8/) | 基于 MFCC + GMM-HMM 的 0–9 孤立数字语音识别（录音、训练、评估、预测） | Python 3，依赖见 [requirements.txt](Lab8/requirements.txt)；麦克风模式需 PyAudio + PortAudio |
| [mahjongHelper/](mahjongHelper/) | 麻将牌面旋转框检测（YOLOv8-OBB）、昇腾/ONNX 双后端推理客户端与 SSD1306 OLED 驱动 | C++20、CMake 3.22+、OpenCV 4、yaml-cpp；推理需 Ascend CANN 或 ONNX Runtime，训练需 LibTorch + CUDA |

## mahjongHelper

麻将辅助识别项目，分为训练、推理后端、客户端和屏幕驱动四个模块：

- `YOLO/`：C++20 + LibTorch 实现的旋转框目标检测网络（C2f、SPPF、FPN/PAN 与三尺度解耦头，支持水平框预训练和旋转框微调）、数据增强工具 `enhanceData`，以及不依赖 LibTorch 的预处理库 `yolo_preprocess` 和 OBB 解码/NMS 库 `yolo_decode`。训练配置参考 [example.toml](mahjongHelper/YOLO/example.toml)。
- `backend/`：推理后端抽象（`InferBackend`），通过 CMake 变量 `INFER_BACKEND` 在 `ASCEND`（AscendCL `.om`）与 `ONNX`（ONNX Runtime `.onnx`）之间切换。
- `mahjongCalculater.cpp`：实时检测客户端，从摄像头（默认 `/dev/video0`）或视频文件读帧，显示检测结果并写出 `result.mp4`。
- `OLEDDriver/`：Atlas 200I DK A2 + Pioneer600 的 SSD1306 128×64 4 线 SPI C++20 驱动，支持 `cv::Mat` 直接渲染和 PC 仿真模式，详见 [OLEDDriver/README.md](mahjongHelper/OLEDDriver/README.md)。

开发板端编译客户端（默认 `INFER_BACKEND=ASCEND`，若 CMake 未自动找到 CANN，可先 source CANN 的 `set_env.sh` 或传 `-DASCEND_CANN_PATH=...`）：

```bash
cd mahjongHelper
cmake -S . -B build -DINFER_BACKEND=ASCEND
cmake --build build -j
```

PC 端使用 ONNX Runtime 编译客户端（非系统包安装时传 `-DONNXRUNTIME_ROOT=...`）：

```bash
cd mahjongHelper
cmake -S . -B build-onnx -DINFER_BACKEND=ONNX
cmake --build build-onnx -j
```

运行客户端：

```bash
./build/mahjongCalculater <model_path> <data_yml> [camera_or_video]
```

独立编译 YOLO 训练与数据增强工具（需要 LibTorch、CUDA 和 yaml-cpp）：

```bash
cd mahjongHelper/YOLO
cmake -S . -B build
cmake --build build -j
./build/train example.toml
```

## 各实验说明

### Lab1

手写 C 版 SMO SVM（`SVM.c`、`SVM.h`），配套 `HandleData.c`、`train.c`、`test.c` 用于离线整理数据和训练测试。对战客户端包括 `RPS.c`、`MarkovClient.c`、`SVM_Client.c`、`Markov_SVM_Client.c` 和 `RPSSVM.c`，默认连接课程服务器 `eelab.madeinpku.club:8888`。

```bash
cd Lab1
gcc Markov_SVM_Client.c SVM.c -o markov_svm_client -lcjson -lm
```

### Lab2

硬件部分为 `BMP280.c/.h` 和 `test_temp_capture.c`，通过 Linux I²C 读取温压数据。聚类部分包含标准 K-means、多项式核、RBF 核和扩散核，均有 CPU（`.c`）和 CUDA（`.cu`）实现。

CPU 最小流程（生成 1,000 个二维样本，聚成 2 簇并绘制 `result.ppm`）：

```bash
cd Lab2
gcc generate_data_blobs.c -o generate_data.out -lm
gcc K_means.c -o K_means.out -lm
gcc generate_graph.c -o generate_graph.out -lm
./generate_data.out && ./K_means.out && ./generate_graph.out result.ppm
```

`test.sh` 会自动编译指定 `.cu` 文件，并在 blobs、circles、moons、bars 四组数据上批量测试：

```bash
cd Lab2
bash test.sh K_means_with_diffusion_kernel_cuda.cu diffusion_cuda
```

### Lab3

包含 5 个独立 CMake 子工程：`ColorConversion`、`PerspectiveTransformation`、`findContours`、`hough` 和 `AutoReform`。各子工程的 `CMakeLists.txt` 均要求 `OpenCV 5.0`，`AutoReform` 另需 CUDA。

```bash
cd Lab3/ColorConversion
cmake -S . -B build
cmake --build build
```

### Lab4

默认 `CMakeLists.txt` 构建 CUDA 版手写数字识别流水线：`idx2raw`、`picToVec`、`raw2db`、`train`、`test`（要求 CMake 3.22+、OpenCV 4 和 CUDA）。目录里同时放了 CPU 与单次/A100 版本源码（`SVM/SVM.c`、`train_cpu.cpp`、`train_cpu_batch.cpp`、`trainInOneGo.cpp`、`benchmark_cpu.cpp`、`benchmarkforA100.cpp`），需要时可单独编译。

```bash
cd Lab4
cmake -S . -B build
cmake --build build -j
```

### Lab6

`Section1` 构建 `faceDetect` 和 `privacyProtect`，`Section2` 构建 `track`（CAMShift 目标跟踪，命令行传入视频路径）。`Section1` 源码里硬编码了 `/home/HwHiAiUser/haarcascade_frontalface_default.xml`、`/home/HwHiAiUser/haarcascade_eye.xml` 和 `/dev/video0`，换机器运行前需先改路径。

### Lab7

- `PCF8591.c/.h`：Linux I²C ADC/DAC 驱动。
- `SignClassifier_nn/`：构建 5 类 HSV 手势 CNN 训练/测试程序 `SignClassifier`（配置模板见 [example_config.toml](Lab7/SignClassifier_nn/example_config.toml)）和实时控灯程序 `GestureControlLED`（打不开 `/dev/i2c-7` 时自动切到仿真模式）。

```bash
cd Lab7/SignClassifier_nn
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/libtorch
cmake --build build -j
./build/SignClassifier config.toml
```

- `SignClassifier_YOLO/`：34 类手势目标检测工程，构建步骤、数据标注格式和 TensorBoard 日志查看方式见 [Lab7/SignClassifier_YOLO/README.md](Lab7/SignClassifier_YOLO/README.md)。

### Lab8

支持录制音频样本、划分数据集训练 GMM-HMM、交叉验证评估与单句预测。安装 PyAudio 和 PortAudio 后可使用 `record` 录音，或在 `predict` 时省略 WAV 参数直接走麦克风输入。

```bash
cd Lab8
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python digit_recognition.py train --data-dir /path/to/dataset
python digit_recognition.py predict /path/to/sample.wav
```

`train` 支持 `--data-dir`（含 `groups.csv`、`meta.json` 或 `序号_数字.wav` 的目录）和 `--data-zip`（含 `groups.csv` 的 ZIP），默认模型保存为 `digit_hmm.pkl`。
