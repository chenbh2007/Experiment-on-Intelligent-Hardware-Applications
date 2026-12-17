# 人工智能硬件应用实验 & 综合项目：mahjongHelper

本仓库包含人工智能硬件应用课程的综合大项目 **`mahjongHelper`**（面向华为 Atlas 200I DK A2 开发板与 Pioneer600 扩展板的立直麻将实时视觉识别与辅助决策系统），以及课程平时实验（[Lab1](Lab1/README.md)–[Lab8](Lab8/README.md)）。课程任务要求见 [ailab.pdf](ailab.pdf)。

---

## 综合项目：mahjongHelper

`mahjongHelper` 是一套从底层模型训练、端侧推理到麻将规则计算与嵌入式外设交互完整自研的 C++20 工程，能够在摄像头实时视频流中识别旋转麻将牌面、自动划分手牌/副露/宝牌指示牌区域，并在开发板 OLED 屏幕或 PC 窗口上实时输出**平面何切推荐**或**和牌役种与点数计算结果**。

### 系统流程与核心特性

1. **自研 C++20 + LibTorch 旋转框检测训练框架（`YOLO/`）**
   - 从零实现 YOLOv8-OBB 网络结构（C2f、SPPF、FPN/PAN 与三尺度解耦头），支持水平框预训练与旋转框微调（`train`、`finetune`），以及权重迁移工具（`expand_head`、`expand_input`）和数据增强工具（`enhanceData`）。
   - 推理侧的预处理与标签映射（`yolo_preprocess`）、OBB 解码与旋转 NMS（`yolo_decode`）完全不依赖 LibTorch，可直接部署到边缘开发板。
2. **解耦的多后端推理引擎（`backend/`）**
   - 通过 `InferBackend` 抽象推理接口，使用 CMake 选项 `INFER_BACKEND` 在华为昇腾 **AscendCL（`.om`）**、PC 端 **ONNX Runtime（`.onnx`）** 与 **OpenAI 兼容视觉大模型后端（`VLLM`）** 之间无缝切换。
   - `VllmBackend` 通过结构化 JSON 输出向 vLLM / 云端 VLM 请求旋转锚框，并在后端内部按解码逆变换合成为伪 YOLO 三尺度特征图，实现下游解码、ROI 分组与客户端逻辑零改动复用（适合离线对照实验与跨域视频自动预标注）。
3. **牌面空间分组与多帧跟踪（`detectROI.cpp`、`tile_tracker.hpp`）**
   - 基于并查集与几何聚类将检测到的旋转框自动划分为手牌区、副露区与宝牌指示牌。
   - 支持 **90° 旋转副露（吃/碰/明杠/暗杠）**、**待牌手牌**与**宝牌指示牌**识别，并结合多帧跟踪平滑检测抖动。
4. **双客户端与规则计算引擎**
   - **平面何切客户端（`mahjongCalculator`）**：集成 `mahjong-cpp`，根据当前识别出的手牌、副露、宝牌指示牌与场况自动估算巡目与剩余牌山，实时计算向听数、进张数与期望打点，给出排序后的何切建议。
   - **和牌算点客户端（`agariCalculator`）**：基于自研立直麻将算点库（`calculator/`，包含面子拆解、役种判定、符数与点数计算），实时识别和牌牌型并输出役种与番/符/点数。
   - **视频自动预标注工具（`prelabel_video`）**：按指定步长抽取视频帧并输出检测标签与可视化结果，用于快速扩充训练数据集。
5. **开发板外设交互（`OLEDDriver/`、`ON_BOARD` 模式）**
   - 集成自研 Atlas 200I DK A2 + Pioneer600 的 SSD1306 128×64 4 线 SPI C++20 驱动（详见 [OLEDDriver/README.md](mahjongHelper/OLEDDriver/README.md)）。
   - 通过 `/dev/i2c-7` 读取摇杆按键，支持在 OLED 上翻页浏览何切候选、配置场风/自风/本场/立直棒/自摸与立直等场况参数。

### 模块总览

| 路径 | 职责 |
| --- | --- |
| [mahjongHelper/YOLO/](mahjongHelper/YOLO/) | YOLOv8-OBB 训练/微调、数据增强、无 LibTorch 预处理（`yolo_preprocess`）与 OBB 解码（`yolo_decode`） |
| [mahjongHelper/backend/](mahjongHelper/backend/) | 推理后端抽象（`InferBackend`），支持 `ASCEND`、`ONNX` 与 `VLLM`（配置模板见 [vllm_config.example.yaml](mahjongHelper/backend/vllm_config.example.yaml)） |
| [mahjongHelper/detectROI.cpp](mahjongHelper/detectROI.cpp) / [tile_tracker.hpp](mahjongHelper/tile_tracker.hpp) | 旋转牌面 ROI 分组（手牌、90° 副露、宝牌指示牌）与帧间跟踪 |
| [mahjongHelper/calculator/](mahjongHelper/calculator/) | 自研立直麻将面子拆解、役种、符数与点数计算库（`mahjong_calculator`） |
| [mahjongHelper/mahjongCalculator.cpp](mahjongHelper/mahjongCalculator.cpp) | `mahjong-cpp` 驱动的实时平面何切客户端 |
| [mahjongHelper/agariCalculator.cpp](mahjongHelper/agariCalculator.cpp) | 实时和牌役种与点数计算客户端 |
| [mahjongHelper/prelabel_video.cpp](mahjongHelper/prelabel_video.cpp) | 视频帧自动预标注工具 |
| [mahjongHelper/OLEDDriver/](mahjongHelper/OLEDDriver/) | SSD1306 OLED SPI 驱动、字体渲染与 PC 仿真支持 |
| [mahjongHelper/third-party/](mahjongHelper/third-party/) | 第三方库：`mahjong-cpp`、`cJSON` |

### 编译与运行

依赖要求：C++20、CMake 3.22+、OpenCV 4、`yaml-cpp`；推理需 Ascend CANN、ONNX Runtime 或 `curl`（`VLLM` 后端），训练需 LibTorch + CUDA。

#### 1. 开发板端编译（Ascend + OLED/摇杆）

若 CMake 未自动找到 CANN，请先 `source` CANN 的 `set_env.sh` 或传 `-DASCEND_CANN_PATH=...`：

```bash
cd mahjongHelper
cmake -S . -B build \
  -DINFER_BACKEND=ASCEND \
  -DON_BOARD=ON \
  -DRelease=ON
cmake --build build -j
```

#### 2. PC 端编译（ONNX Runtime + OpenCV 窗口可视化）

若 ONNX Runtime 非系统包安装，可额外传入 `-DONNXRUNTIME_ROOT=/path/to/onnxruntime`：

```bash
cd mahjongHelper
cmake -S . -B build-onnx \
  -DINFER_BACKEND=ONNX \
  -DXWINDOW_FORWARD=ON
cmake --build build-onnx -j
```

#### 3. VLM / vLLM 对照与预标注后端编译

```bash
cd mahjongHelper
cmake -S . -B build-vllm \
  -DINFER_BACKEND=VLLM \
  -DXWINDOW_FORWARD=ON
cmake --build build-vllm -j
```

运行时将 [mahjongHelper/backend/vllm_config.example.yaml](mahjongHelper/backend/vllm_config.example.yaml)（或自定义 YAML）作为 `<model_path>` 传入，也支持通过环境变量 `VLLM_BASE_URL`、`VLLM_MODEL`、`VLLM_API_KEY`（或 `OPENAI_API_KEY`）覆盖配置：

```bash
export VLLM_BASE_URL="https://your-endpoint/v1/chat/completions"
export VLLM_MODEL="your-vlm-model"
export VLLM_API_KEY="your-api-key"
./build-vllm/mahjongCalculator backend/vllm_config.example.yaml <data_yml> [camera_or_video]
```

常用 CMake 选项：
- `INFER_BACKEND`：`ASCEND`（默认）、`ONNX` 或 `VLLM`
- `ON_BOARD`：启用 SSD1306 OLED 与 I²C 摇杆交互（默认 `OFF`）
- `XWINDOW_FORWARD`：启用 OpenCV HighGUI 实时窗口显示（默认 `OFF`）
- `Release`：关闭调试用的 `result.mp4` 录像输出（默认 `OFF`）
- `BUILD_CALCULATOR_TESTS` / `BUILD_ROI_TESTS`：构建算点库与 ROI 分组单元测试

#### 4. 运行客户端与工具

```bash
# 实时平面何切客户端（省略第 3 个参数时默认打开 /dev/video0）
./build/mahjongCalculator <model_path> <data_yml> [camera_or_video]

# 实时和牌算点客户端
./build/agariCalculator <model_path> <data_yml> [camera_or_video]

# 视频自动预标注
./build/prelabel_video <model_path> <data_yml> <video_path> <output_dir> [stride=15] [conf_thresh=0.45] [nms_iou=0.5] [save_vis=1] [device_id=0]
```

> 注：模型权重（`.om` / `.onnx` / `.pt`）与测试视频未纳入 Git 版本控制，需自行准备或从 Release 附件获取。

#### 5. 独立编译 YOLO 训练与数据增强工具（PC / GPU）

训练配置参考 [mahjongHelper/YOLO/example.toml](mahjongHelper/YOLO/example.toml)：

```bash
cd mahjongHelper/YOLO
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/libtorch
cmake --build build -j
./build/train example.toml
```

---

## 课程平时实验

各平时实验的目录结构、依赖与编译运行说明已整理至对应子目录的 `README.md`：

| 目录 | 实验内容 | 主要技术 / 硬件 | 文档 |
| --- | --- | --- | --- |
| [Lab1/](Lab1/) | 猜拳对战客户端、马尔可夫预测、手写 C 版 SMO SVM 与融合策略 | C、cJSON | [Lab1/README.md](Lab1/README.md) |
| [Lab2/](Lab2/) | BMP280 I²C 温压采集、CPU / CUDA 核 K-means 与 PPM 绘图 | C、CUDA、cuBLAS、I²C | [Lab2/README.md](Lab2/README.md) |
| [Lab3/](Lab3/) | 颜色转换、透视变换、轮廓提取、霍夫圆检测与 CUDA 自动矫正 | C++17、CMake、OpenCV、CUDA | [Lab3/README.md](Lab3/README.md) |
| [Lab4/](Lab4/) | MNIST 手写数字识别（手写 C / CUDA SMO SVM 完整流水线） | C/C++17、CUDA、OpenCV | [Lab4/README.md](Lab4/README.md) |
| [Lab6/](Lab6/) | Haar 级联人脸/人眼检测、人脸隐私保护与 CAMShift 目标跟踪 | C++17、CMake、OpenCV | [Lab6/README.md](Lab6/README.md) |
| [Lab7/](Lab7/) | PCF8591 I²C 驱动、LibTorch 手势 CNN 控灯与自研 C++20 YOLO 手势检测 | C++17/20、LibTorch、CUDA、I²C | [Lab7/README.md](Lab7/README.md) |
| [Lab8/](Lab8/) | 基于 MFCC + GMM-HMM 的 0–9 孤立数字语音识别 | Python 3、MFCC、GMM-HMM | [Lab8/README.md](Lab8/README.md) |

---

## 开源许可与第三方组件

本项目采用 **GNU General Public License v3.0 (GPL-3.0)** 许可协议，详见 [LICENSE](LICENSE)；第三方组件及其许可声明见 [NOTICE](NOTICE)。
