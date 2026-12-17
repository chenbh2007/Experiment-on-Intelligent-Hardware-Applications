# Lab2：BMP280 温压采集与核 K-means 聚类

本实验包含两部分：
1. 面向 Linux I²C 总线的 BMP280 温度/气压传感器驱动与采集测试；
2. 多种核 K-means 聚类算法（标准 K-means、多项式核、RBF 核、扩散核）的 CPU 与 CUDA 实现，以及数据生成与 PPM 绘图工具。

## 目录结构

| 文件 | 说明 |
| --- | --- |
| `BMP280.h` / `BMP280.c` | BMP280 I²C 传感器驱动 |
| `test_temp_capture.c` | 温压采集测试程序 |
| `K_means.c` | 标准 K-means（CPU） |
| `K_means_with_poly_kernel.c` | 多项式核 K-means（CPU） |
| `K_means_with_kernel.c` / `K_means_with_kernel_cuda.cu` | 核 K-means（CPU / CUDA） |
| `K_means_with_diffusion_kernel.c` / `K_means_with_diffusion_kernel_cuda.cu` | 扩散核 K-means（CPU / CUDA） |
| `generate_data*.c` | 二维测试数据生成工具（`blobs`、`circle`、`circles`、`moons`、`bars`） |
| `generate_graph.c` | 将聚类结果渲染为 `.ppm` 图像 |
| `test.sh` | CUDA 版本在四组数据集上的批量编译与测试脚本 |

## 依赖

- GCC
- 硬件采集需 Linux I²C 设备与 BMP280 传感器
- CUDA 版本需 `nvcc` 与 `cuBLAS`（`-lcublas`）

## 编译与运行示例

### CPU 最小流程（生成 blobs 数据、聚类并输出 `result.ppm`）

```bash
gcc generate_data_blobs.c -o generate_data.out -lm
gcc K_means.c -o K_means.out -lm
gcc generate_graph.c -o generate_graph.out -lm
./generate_data.out && ./K_means.out && ./generate_graph.out result.ppm
```

### CUDA 批量测试

`test.sh` 会自动在 `blobs`、`circles`、`moons`、`bars` 四组数据集上各跑 5 次并输出 PPM 结果：

```bash
bash test.sh K_means_with_diffusion_kernel_cuda.cu diffusion_cuda
```
