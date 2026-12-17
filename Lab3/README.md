# Lab3：OpenCV 图像处理与 CUDA 自动矫正

本目录包含 5 个独立的 CMake 子工程，涵盖基础图像处理算子与基于 CUDA 的图像自动矫正。

## 子工程列表

| 目录 | 功能 | 主要依赖 |
| --- | --- | --- |
| `ColorConversion/` | 颜色空间转换 | C++17、CMake、OpenCV 5.0 |
| `PerspectiveTransformation/` | 透视变换 | C++17、CMake、OpenCV 5.0 |
| `findContours/` | 轮廓提取与绘制 | C++17、CMake、OpenCV 5.0 |
| `hough/` | 霍夫圆检测 | C++17、CMake、OpenCV 5.0 |
| `AutoReform/` | 基于 CUDA 的图像自动矫正 | C++17、CMake、OpenCV 5.0、CUDA |

## 编译示例

各子工程均采用标准 CMake 构建流程，以 `ColorConversion` 为例：

```bash
cd ColorConversion
cmake -S . -B build
cmake --build build -j
```

> 各子工程的 `CMakeLists.txt` 默认查找 `OpenCV 5.0`；如果环境中是 OpenCV 4，可按需调整对应 `CMakeLists.txt` 中的版本号。
