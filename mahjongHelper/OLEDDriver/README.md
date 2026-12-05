# OLEDDriver（SSD1306 128×64 4 线 SPI C++20 驱动）

面向 **华为 Atlas 200I DK A2 + Pioneer600 扩展板** 0.96 寸 128×64 单色 OLED（SSD1306，4 线 SPI）的零外部硬件库依赖 C++20 RAII 驱动。

## 硬件引脚对应（默认值对齐 `ailab.pdf` 第 2.3.3 节）

| OLED 引脚 | 40Pin 物理引脚 | 华为内部组-号 | 默认 Linux 配置 |
| :--- | :--- | :--- | :--- |
| `DIN` (`MOSI`) | PIN 19 | — | `/dev/spidev0.0` |
| `CLK` (`SCLK`) | PIN 23 | — | `/dev/spidev0.0`（Mode 0，1 MHz） |
| `CS` | PIN 24 | — | `/dev/spidev0.0`（内核自动片选） |
| `D/C` | PIN 36 (`GPIO16`) | `2-17` | Sysfs GPIO **`81`** |
| `RES` | PIN 33 (`GPIO13`) | `4-00` | Sysfs GPIO **`128`** |

> 若系统禁用了 `/sys/class/gpio`，可在 `Config::transport.dcPin` / `resPin` 中改用 `GpioPinConfig::chardev("/dev/gpiochipX", offset)`，无需安装 `libgpiod-dev`（直接调用 Linux 内核 `<linux/gpio.h>` ioctl）。

## 目录结构

- `LinuxTransport.hpp/.cpp`：Linux `/dev/spidev*` 与 GPIO（Sysfs / CharDev）底层封装，及 PC 模拟用的 `NullTransport`
- `SSD1306.hpp/.cpp`：SSD1306 核心驱动、1024 字节显存、2D 绘图与文本渲染、PBM/ASCII 调试导出
- `Font5x7.hpp`：内置 5×7 ASCII 点阵字库（`0x20..0x7E`）
- `OledOpenCV.hpp`：可选的纯头文件 OpenCV 4 适配（`oled::drawMat`，支持固定阈值、Otsu 与 Floyd-Steinberg 抖动）
- `demo.cpp`：命令行演示程序
- `test_oled.cpp`：不依赖实物的自动化单元测试

## 独立编译与测试

```bash
cd mahjongHelper/OLEDDriver
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### 在 PC 上模拟预览

```bash
./build/oled_demo --sim --ascii --save-pbm /tmp/oled_preview.pbm
```

### 在 Atlas 200I DK A2 开发板上运行

```bash
sudo ./build/oled_demo
# 或自定义文字 / 更高 SPI 速率（例如 4 MHz）
sudo ./build/oled_demo --speed 4000000 --text "Hand: 123m 456p\nCut: 0p"
```

## 集成到 `mahjongHelper/CMakeLists.txt`

在 `mahjongHelper/CMakeLists.txt` 中加入：

```cmake
add_subdirectory(OLEDDriver)
target_link_libraries(mahjongCalculater PRIVATE oled::driver)
# 如果还要在代码里使用 OledOpenCV.hpp，且已链接 OpenCV：
# target_link_libraries(mahjongCalculater PRIVATE oled::opencv)
```

## C++ 调用示例

```cpp
#include "OLEDDriver/SSD1306.hpp"
#include "OLEDDriver/OledOpenCV.hpp" // 可选：仅在需要直接刷 cv::Mat 时引入

int main() {
    oled::SSD1306::Config cfg;
    cfg.transport.spiSpeedHz = 4'000'000; // 可按需提升至 4~8 MHz
    cfg.allowSimulationFallback = true;   // 无硬件环境时自动退化为模拟模式

    oled::SSD1306 disp(cfg);
    disp.clear();
    disp.drawRect(0, 0, 128, 64);
    disp.drawText(6, 8, "Mahjong Helper", 1);
    disp.drawText(6, 24, "Cut: 5p", 2);
    disp.display();
    return 0;
}
```
