# Lab6：人脸检测、隐私保护与 CAMShift 目标跟踪

本实验基于 OpenCV 实现实时人脸/人眼检测、人脸区域隐私保护以及视频目标跟踪。

## 目录结构

| 目录 | 构建目标 | 说明 |
| --- | --- | --- |
| `Section1/` | `faceDetect`、`privacyProtect` | Haar 级联人脸与人眼检测、人脸隐私保护（模糊/遮挡） |
| `Section2/` | `track` | 基于 CAMShift 的视频目标跟踪 |

## 依赖

- C++17、CMake
- OpenCV（含 `core`、`imgproc`、`objdetect`、`video`、`videoio`、`highgui`）
- 实时检测需摄像头与 Haar 级联 XML 模型文件

## 编译与运行

```bash
# Section1
cd Section1
cmake -S . -B build
cmake --build build -j

# Section2
cd ../Section2
cmake -S . -B build
cmake --build build -j
./build/track /path/to/video.mp4
```

> 注意：`Section1` 源码中默认硬编码了开发板路径 `/home/HwHiAiUser/haarcascade_frontalface_default.xml`、`/home/HwHiAiUser/haarcascade_eye.xml` 与摄像头 `/dev/video0`，换机运行前请先按实际环境修改。
